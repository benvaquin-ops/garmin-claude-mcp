import { McpAgent } from "agents/mcp";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { z } from "zod";
import OAuthProvider from "@cloudflare/workers-oauth-provider";

const BASE = "https://intervals.icu/api/v1";
const TIMEZONE = "Europe/Paris";

type Json = Record<string, any>;
type Stream = { type: string; data: (number | null)[] };

const READ = { readOnlyHint: true };
const activityId = z
  .string()
  .regex(/^i?\d+$/)
  .describe("Activity id from getRecentActivities, e.g. i123456789");

/** YYYY-MM-DD in the athlete's timezone, offset by a number of days. */
function localDate(offsetDays = 0) {
  return new Date(Date.now() + offsetDays * 86400000).toLocaleDateString("sv-SE", { timeZone: TIMEZONE });
}

function round(n: number | null | undefined, digits = 0) {
  return typeof n === "number" && Number.isFinite(n) ? Number(n.toFixed(digits)) : null;
}

/** m/s to "m:ss" per km. */
function pace(speed: number | null | undefined) {
  if (!speed || speed < 0.3) return null;
  const s = Math.round(1000 / speed);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

/** Removes empty fields so that answers stay short. */
function compact(o: Json): Json {
  return Object.fromEntries(Object.entries(o).filter(([, v]) => v !== null && v !== undefined));
}

/** Runs are recorded in strides (one foot) per minute: double them to get steps. */
function cadence(value: number | null | undefined, isRun: boolean) {
  return typeof value === "number" ? round(isRun ? value * 2 : value) : null;
}

const isRunType = (type: unknown) => /run/i.test(String(type));

function summary(a: Json): Json {
  const run = isRunType(a.type);
  const speed = a.moving_time ? (a.distance ?? 0) / a.moving_time : null;
  return compact({
    id: a.id,
    date: a.start_date_local,
    type: a.type,
    name: a.name,
    km: a.distance ? round(a.distance / 1000, 2) : null,
    minutes: round(a.moving_time / 60, 1),
    pace_per_km: run ? pace(speed) : null,
    avg_hr: a.average_heartrate,
    max_hr: a.max_heartrate,
    avg_cadence: cadence(a.average_cadence, run),
    metres_per_beat: run && speed && a.average_heartrate ? round((speed * 60) / a.average_heartrate, 3) : null,
    load: a.icu_training_load,
    elevation_gain_m: round(a.total_elevation_gain),
    rpe: a.icu_rpe,
    feel: a.feel,
  });
}

function lap(i: Json, run: boolean): Json {
  return compact({
    type: i.type,
    label: i.label,
    seconds: i.moving_time ?? i.elapsed_time,
    metres: round(i.distance),
    pace_per_km: run ? pace(i.average_speed) : null,
    avg_hr: round(i.average_heartrate),
    max_hr: round(i.max_heartrate),
    avg_cadence: cadence(i.average_cadence, run),
    step_length_m: round(i.average_stride, 2),
    ground_contact_ms: round(i.average_stance_time),
    vertical_oscillation_mm: round(i.average_vertical_oscillation, 1),
    vertical_ratio_pct: round(i.average_vertical_ratio, 1),
  });
}

/** Full-resolution analysis of a run, plus a curve averaged over fixed steps. */
function analyse(streams: Stream[], hrLimit: number, step: number, warmupMin: number) {
  const get = (t: string) => streams.find((s) => s.type === t)?.data ?? [];
  const time = get("time");
  const hr = get("heartrate");
  const cad = get("cadence");
  const speed = get("velocity_smooth");
  const gct = get("stance_time");

  type Point = { t: number; dt: number; hr: number | null; spm: number | null; v: number | null; gct: number | null; run: boolean };
  const start = time[0] ?? 0;
  const points: Point[] = time.map((t, i) => {
    const spm = cad[i] != null ? cad[i]! * 2 : null;
    const v = speed[i] ?? null;
    return {
      t: (t ?? 0) - start,
      // Long gaps are pauses: they must not weigh on the averages.
      dt: Math.min(Math.max((time[i + 1] ?? (t ?? 0) + 1) - (t ?? 0), 0), 5),
      hr: hr[i] || null,
      spm,
      v,
      gct: gct[i] || null,
      run: spm !== null && spm >= 140 && v !== null && v >= 1.5,
    };
  });

  const sum = (ps: Point[]) => ps.reduce((n, p) => n + p.dt, 0);
  const avg = (ps: Point[], key: "hr" | "spm" | "v" | "gct") => {
    const ok = ps.filter((p) => p[key] !== null);
    const w = sum(ok);
    return w ? ok.reduce((n, p) => n + p[key]! * p.dt, 0) / w : null;
  };
  const describe = (ps: Point[]) =>
    compact({
      minutes: round(sum(ps) / 60, 1),
      pace_per_km: pace(avg(ps, "v")),
      avg_hr: round(avg(ps, "hr")),
      avg_cadence: round(avg(ps, "spm")),
      ground_contact_ms: round(avg(ps, "gct")),
    });

  const running = points.filter((p) => p.run);
  const above = points.filter((p) => p.hr !== null && p.hr > hrLimit);

  // Drift: loss of speed per heartbeat between both halves, warm-up left out.
  const steady = running.filter((p) => p.t >= warmupMin * 60 && p.hr !== null);
  let drift: Json = { note: "Less than 10 min of running after the warm-up: drift not computed" };
  const total = sum(steady);
  if (total >= 600) {
    let acc = 0;
    const halves: [Point[], Point[]] = [[], []];
    for (const p of steady) {
      halves[acc < total / 2 ? 0 : 1].push(p);
      acc += p.dt;
    }
    const [a, b] = halves.map((h) => avg(h, "v")! / avg(h, "hr")!);
    drift = { percent: round((1 - b / a) * 100, 1), first_half: describe(halves[0]), second_half: describe(halves[1]) };
  }

  const buckets = new Map<number, Point[]>();
  for (const p of points) {
    const k = Math.floor(p.t / step);
    if (!buckets.has(k)) buckets.set(k, []);
    buckets.get(k)!.push(p);
  }

  return {
    running_only: describe(running),
    walking_or_stopped: describe(points.filter((p) => !p.run)),
    hr_limit: { bpm: hrLimit, minutes_above: round(sum(above) / 60, 1), first_time_above_s: above[0]?.t ?? null },
    cardiac_drift: drift,
    curve_columns: ["second", "pace_per_km", "hr", "cadence", "ground_contact_ms"],
    curve: [...buckets].map(([k, ps]) => [
      k * step,
      pace(avg(ps, "v")),
      round(avg(ps, "hr")),
      round(avg(ps, "spm")),
      round(avg(ps, "gct")),
    ]),
  };
}

function reply(data: unknown) {
  return { content: [{ type: "text" as const, text: JSON.stringify(data) }] };
}

export class MyMCP extends McpAgent {
  server = new McpServer({ name: "Intervals.icu", version: "1.0.0" });

  private authHeader() {
    return `Basic ${btoa(`API_KEY:${this.env.INTERVALS_API_KEY}`)}`;
  }

  private async icu(path: string, init: RequestInit = {}) {
    const res = await fetch(`${BASE}${path}`, {
      ...init,
      headers: { ...init.headers, Authorization: this.authHeader(), "Content-Type": "application/json" },
    });
    if (!res.ok) throw new Error(`intervals.icu ${res.status}: ${await res.text()}`);
    const text = await res.text();
    if (!text) return { ok: true };
    try {
      return JSON.parse(text);
    } catch {
      return { ok: true, raw: text };
    }
  }

  async init() {
    const athlete = this.env.INTERVALS_ATHLETE_ID;

    this.server.tool(
      "getRecentActivities",
      "Short summary of recent activities. Averages include walking breaks.",
      { days: z.number().int().min(1).max(365).optional().describe("Days back, default 14") },
      READ,
      async ({ days = 14 }) => {
        const data: Json[] = await this.icu(`/athlete/${athlete}/activities?oldest=${localDate(-days)}`);
        return reply(data.map(summary));
      },
    );

    this.server.tool(
      "getActivityLaps",
      "Lap by lap detail of one activity: pace, heart rate, cadence, ground contact.",
      { activityId },
      READ,
      async ({ activityId }) => {
        const a: Json = await this.icu(`/activity/${activityId}?intervals=true`);
        return reply({ ...summary(a), laps: (a.icu_intervals ?? []).map((i: Json) => lap(i, isRunType(a.type))) });
      },
    );

    this.server.tool(
      "analyseRun",
      "Second-by-second analysis of one run: running without the walking breaks, time above a heart-rate limit, cardiac drift, and curves.",
      {
        activityId,
        hrLimit: z.number().int().min(80).max(220).optional().describe("Heart-rate limit in bpm, default 145"),
        stepSeconds: z.number().int().min(5).max(120).optional().describe("Curve resolution, default 30"),
        warmupMinutes: z.number().min(0).max(30).optional().describe("Left out of the drift, default 10"),
      },
      READ,
      async ({ activityId, hrLimit = 145, stepSeconds = 30, warmupMinutes = 10 }) => {
        const types = "time,heartrate,cadence,velocity_smooth,stance_time";
        const streams: Stream[] = await this.icu(`/activity/${activityId}/streams.json?types=${types}`);
        return reply(analyse(streams, hrLimit, stepSeconds, warmupMinutes));
      },
    );

    this.server.tool(
      "getProgress",
      "Weekly running totals and every run over several weeks. A rising metres_per_beat on easy runs means better endurance.",
      { weeks: z.number().int().min(1).max(52).optional().describe("Weeks back, default 8") },
      READ,
      async ({ weeks = 8 }) => {
        const data: Json[] = await this.icu(`/athlete/${athlete}/activities?oldest=${localDate(-weeks * 7)}`);
        const runs = data.filter((a) => isRunType(a.type));
        const byWeek: Record<string, Json> = {};
        for (const a of runs) {
          const d = new Date(`${String(a.start_date_local).slice(0, 10)}T00:00:00Z`);
          d.setUTCDate(d.getUTCDate() - ((d.getUTCDay() + 6) % 7));
          const w = (byWeek[d.toISOString().slice(0, 10)] ??= { runs: 0, km: 0, minutes: 0, load: 0 });
          w.runs += 1;
          w.km = round(w.km + (a.distance ?? 0) / 1000, 2);
          w.minutes = round(w.minutes + (a.moving_time ?? 0) / 60, 1);
          w.load += a.icu_training_load ?? 0;
        }
        return reply({ weeks_starting_monday: byWeek, runs: runs.map(summary) });
      },
    );

    this.server.tool(
      "getWellness",
      "Daily sleep, HRV, resting heart rate, and the notes written by logPain.",
      { days: z.number().int().min(1).max(365).optional().describe("Days back, default 7") },
      READ,
      async ({ days = 7 }) => {
        const data: Json[] = await this.icu(`/athlete/${athlete}/wellness?oldest=${localDate(-days)}&newest=${localDate()}`);
        return reply(
          data.map((d) =>
            compact({
              date: d.id,
              sleep_hours: d.sleepSecs ? round(d.sleepSecs / 3600, 1) : null,
              sleep_score: d.sleepScore,
              hrv: d.hrv,
              resting_hr: d.restingHR,
              vo2max: d.vo2max,
              steps: d.steps,
              fitness: round(d.ctl, 1),
              fatigue: round(d.atl, 1),
              notes: d.comments,
            }),
          ),
        );
      },
    );

    this.server.tool(
      "logPain",
      "Adds a pain note to one day of the intervals.icu calendar. Existing notes are kept. Use only what the athlete said.",
      {
        location: z.string().min(1).max(60).describe("e.g. tibia droit"),
        level: z.number().int().min(0).max(10).describe("0 = no pain, 10 = worst"),
        moment: z.string().max(60).optional().describe("e.g. pendant la course, au repos"),
        note: z.string().max(300).optional(),
        date: z.string().regex(/^\d{4}-\d{2}-\d{2}$/).optional().describe("YYYY-MM-DD, default today"),
      },
      async ({ location, level, moment, note, date = localDate() }) => {
        const rows: Json[] = await this.icu(`/athlete/${athlete}/wellness?oldest=${date}&newest=${date}`);
        const before = rows.find((r) => r.id === date)?.comments;
        const line = [`Douleur ${location} : ${level}/10`, moment, note].filter(Boolean).join(" - ");
        const comments = before ? `${before}\n${line}` : line;
        await this.icu(`/athlete/${athlete}/wellness/${date}`, { method: "PUT", body: JSON.stringify({ comments }) });
        return reply({ saved: true, date, notes: comments });
      },
    );

    this.server.tool(
      "listUpcomingEvents",
      { days: z.number().optional().describe("Days ahead, default 14") },
      async ({ days = 14 }) => {
        const today = localDate();
        const newest = localDate(days);
        const data = await this.icu(`/athlete/${athlete}/events?oldest=${today}&newest=${newest}`);
        return { content: [{ type: "text", text: JSON.stringify(data) }] };
      },
    );

    this.server.tool(
      "createWorkout",
      {
        date: z.string().describe("YYYY-MM-DD"),
        name: z.string(),
        type: z.string().describe("Run, Ride, Swim, etc."),
        description: z.string().describe("Structured steps, e.g. '- 10m Z2\\n- 6x800m Z4, 400m Z1 jog\\n- 10m Z2'"),
      },
      async ({ date, name, type, description }) => {
        const data = await this.icu(`/athlete/${athlete}/events`, {
          method: "POST",
          body: JSON.stringify({ start_date_local: `${date}T00:00:00`, category: "WORKOUT", type, name, description }),
        });
        return { content: [{ type: "text", text: JSON.stringify(data) }] };
      },
    );

    this.server.tool(
      "updateWorkout",
      {
        eventId: z.number().describe("Event ID from listUpcomingEvents"),
        date: z.string().optional().describe("YYYY-MM-DD"),
        name: z.string().optional(),
        type: z.string().optional(),
        description: z.string().optional(),
      },
      async ({ eventId, date, name, type, description }) => {
        const body: Record<string, unknown> = {};
        if (date) body.start_date_local = `${date}T00:00:00`;
        if (name) body.name = name;
        if (type) body.type = type;
        if (description) body.description = description;
        const data = await this.icu(`/athlete/${athlete}/events/${eventId}`, {
          method: "PUT",
          body: JSON.stringify(body),
        });
        return { content: [{ type: "text", text: JSON.stringify(data) }] };
      },
    );

    this.server.tool(
      "deleteEvent",
      { eventId: z.number().describe("Event ID from listUpcomingEvents") },
      async ({ eventId }) => {
        const data = await this.icu(`/athlete/${athlete}/events/${eventId}`, { method: "DELETE" });
        return { content: [{ type: "text", text: JSON.stringify(data) }] };
      },
    );
  }
}

function loginPage(state: string, error: string) {
  return `<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Intervals.icu MCP</title>
  <body style="font-family:system-ui;max-width:20rem;margin:4rem auto">
  <h2>Intervals.icu MCP</h2>
  <p style="color:#c00">${error}</p>
  <form method="post">
    <input type="hidden" name="state" value="${state}">
    <input type="password" name="password" placeholder="Password" autofocus
           style="width:100%;padding:.5rem;margin-bottom:.5rem">
    <button style="width:100%;padding:.5rem">Authorize</button>
  </form></body>`;
}

const defaultHandler = {
  async fetch(request: Request, env: any) {
    const url = new URL(request.url);
    if (url.pathname !== "/authorize") return new Response("Not found", { status: 404 });
    const html = { "content-type": "text/html;charset=utf-8" };

    if (request.method === "GET") {
      const info = await env.OAUTH_PROVIDER.parseAuthRequest(request);
      return new Response(loginPage(btoa(JSON.stringify(info)), ""), { headers: html });
    }

    const body = await request.formData();
    const state = String(body.get("state") ?? "");
    if (String(body.get("password")) !== env.MCP_PASSWORD) {
      return new Response(loginPage(state, "Wrong password"), { status: 401, headers: html });
    }

    const info = JSON.parse(atob(state));
    const { redirectTo } = await env.OAUTH_PROVIDER.completeAuthorization({
      request: info,
      userId: "owner",
      metadata: {},
      scope: info.scope ?? [],
      props: {},
    });
    return Response.redirect(redirectTo, 302);
  },
};

export default new OAuthProvider({
  apiRoute: "/mcp",
  apiHandler: MyMCP.serve("/mcp") as any,
  defaultHandler: defaultHandler as any,
  authorizeEndpoint: "/authorize",
  tokenEndpoint: "/token",
  clientRegistrationEndpoint: "/register",
});
