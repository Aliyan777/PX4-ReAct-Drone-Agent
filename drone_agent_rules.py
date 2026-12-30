"""Rule-based ReAct-style drone controller with error recovery. No LLM.

Test : python3 drone_agent_rules.py --demo "move 10 m north, then land"
Fly  : python3 drone_agent_rules.py "take off to 5 m, fly 10 m north, then land"
"""
import ast, asyncio, json, math, operator, re, sys, urllib.request

MAX_STEPS, MAX_ERRORS = 20, 4
MAX_ALT, MAX_LEG, MAX_WIND = 20.0, 50.0, 10.0   # m, m, m/s

# ---------------- math and API tools ----------------
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.USub: operator.neg}
FUNCS = {"sqrt": math.sqrt, "hypot": math.hypot}

def calculate(expression: str):
    def ev(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) in FUNCS:
            return FUNCS[n.func.id](*map(ev, n.args))
        raise ValueError("unsupported expression")
    return ev(ast.parse(expression, mode="eval").body)

def http_json(url, body=None, headers=None):
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(url, data=data, headers=headers or {})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)

# ---------------- drone ----------------
async def first(stream, timeout=10):
    async def get():
        async for item in stream:
            return item
    return await asyncio.wait_for(get(), timeout)

async def wait_until(stream, ok, timeout):
    async def get():
        async for item in stream:
            if ok(item):
                return item
    return await asyncio.wait_for(get(), timeout)

class PX4Drone:
    async def connect(self):
        from mavsdk import System
        self.d = System()
        await self.d.connect(system_address="udpin://0.0.0.0:14540")
        await wait_until(self.d.core.connection_state(), lambda s: s.is_connected, 30)

    async def status(self):
        p = await first(self.d.telemetry.position())
        return {"lat": p.latitude_deg, "lon": p.longitude_deg,
                "alt_m": round(p.relative_altitude_m, 1),
                "in_air": await first(self.d.telemetry.in_air())}

    async def takeoff(self, altitude: float):
        await wait_until(self.d.telemetry.health(),
                         lambda h: h.is_global_position_ok and h.is_home_position_ok, 60)
        await self.d.action.set_takeoff_altitude(altitude)
        await self.d.action.arm()
        await self.d.action.takeoff()
        await wait_until(self.d.telemetry.position(),
                         lambda p: p.relative_altitude_m >= altitude * 0.9, 40)
        return await self.status()

    async def move(self, north_m: float, east_m: float):
        p = await first(self.d.telemetry.position())
        lat = p.latitude_deg + north_m / 111_320
        lon = p.longitude_deg + east_m / (111_320 * math.cos(math.radians(p.latitude_deg)))
        await self.d.action.goto_location(lat, lon, p.absolute_altitude_m, 0)
        await wait_until(self.d.telemetry.position(), lambda q: math.hypot(
            (q.latitude_deg - lat) * 111_320,
            (q.longitude_deg - lon) * 111_320 * math.cos(math.radians(lat))) < 1.0, 60)
        return await self.status()

    async def land(self):
        await self.d.action.land()
        await wait_until(self.d.telemetry.in_air(), lambda a: not a, 90)
        return await self.status()

class FakeDrone:
    """In-memory stand-in, so the loop can be tested without PX4."""
    def __init__(self): self.s = {"lat": 47.397, "lon": 8.546, "alt_m": 0.0, "in_air": False}
    async def connect(self): pass
    async def status(self): return dict(self.s)
    async def takeoff(self, altitude):
        self.s.update(alt_m=altitude, in_air=True); return await self.status()
    async def move(self, north_m, east_m):
        if not self.s["in_air"]: raise RuntimeError("drone is on the ground; take off first")
        return await self.status()
    async def land(self):
        self.s.update(alt_m=0.0, in_air=False); return await self.status()

# ---------------- tools with safety checks ----------------
def make_tools(drone):
    async def calc(expression): return calculate(expression)

    async def weather():
        s = await drone.status()
        try:
            j = await asyncio.to_thread(http_json,
                "https://api.open-meteo.com/v1/forecast?"
                f"latitude={s['lat']}&longitude={s['lon']}"
                "&current=wind_speed_10m,wind_gusts_10m&wind_speed_unit=ms")
        except OSError:  # no internet: acceptable in simulation only
            return {"wind_ms": 0, "note": "weather unavailable, assumed calm (simulation)"}
        c = j["current"]
        return {"wind_ms": c["wind_speed_10m"], "gust_ms": c["wind_gusts_10m"],
                "limit_ms": MAX_WIND}

    async def takeoff(altitude):
        if not 1 <= float(altitude) <= MAX_ALT:
            raise ValueError(f"altitude must be 1 to {MAX_ALT} m")
        if (await drone.status())["in_air"]:
            raise RuntimeError("already in the air; do NOT take off again. Continue the goal")
        if (await weather())["wind_ms"] > MAX_WIND:
            raise RuntimeError("wind is above the limit; do not fly")
        return await drone.takeoff(float(altitude))

    async def move(north_m=0, east_m=0):
        if math.hypot(float(north_m), float(east_m)) > MAX_LEG:
            raise ValueError(f"one move must be <= {MAX_LEG} m; split it into legs")
        return await drone.move(float(north_m), float(east_m))

    return {"calculate": (calc, "expression"), "weather": (weather, ""),
            "status": (drone.status, ""), "takeoff": (takeoff, "altitude"),
            "move": (move, "north_m, east_m"), "land": (drone.land, "")}

# ---------------- reason: goal text -> list of actions ----------------
NUM = r"(\d+(?:\.\d+)?)\s*(?:m|meters?|metres?)?"
DIRS = {"north": (1, 0), "south": (-1, 0), "east": (0, 1), "west": (0, -1)}

def move_step(n, e):
    return ("move", {"north_m": n, "east_m": e})

def plan(goal):
    steps = []
    for part in re.split(r",(?![^()]*\))|;|\bthen\b|\band\b", goal.lower()):
        part = part.strip(" .")
        if not part:
            continue
        if m := re.fullmatch(rf"take ?off(?: (?:to )?{NUM})?", part):
            steps.append(("takeoff", {"altitude": float(m[1] or 5)}))
        elif m := re.fullmatch(rf"(?:fly|move|go) {NUM} (north|south|east|west)", part):
            n, e = DIRS[m[2]]
            steps.append(move_step(n * float(m[1]), e * float(m[1])))
        elif m := re.fullmatch(rf"(?:fly )?(?:a )?square(?: of)?(?: side)? {NUM}", part):
            d = float(m[1])
            steps += [move_step(d, 0), move_step(0, d), move_step(-d, 0), move_step(0, -d)]
        elif m := re.fullmatch(r"calculate (.+)", part):
            steps.append(("calculate", {"expression": m[1]}))
        elif part in ("land", "weather", "status"):
            steps.append((part, {}))
        else:  # refuse the whole goal before anything moves
            raise ValueError(f"I do not understand: '{part}'")
    return steps

# ---------------- reflect: error -> corrective actions ----------------
def reflect(error, action, args):
    """Return (lesson, replacement steps), or None if there is no safe fix."""
    if "on the ground" in error:
        return "Take off first, then retry.", [("takeoff", {"altitude": 5}), (action, args)]
    if "already in the air" in error:
        return "Already flying, so skip take-off.", []
    if "altitude must be" in error:
        safe = min(max(args["altitude"], 1), MAX_ALT)
        return f"Use the safe altitude {safe} m.", [("takeoff", {"altitude": safe})]
    if "one move must be" in error:
        n, e = args["north_m"], args["east_m"]
        legs = math.ceil(math.hypot(n, e) / MAX_LEG)
        return f"Split into {legs} legs.", [move_step(n / legs, e / legs)] * legs
    if "COMMAND_DENIED" in error:
        return "PX4 may not be ready. Wait and retry.", [(action, args)]
    return None

# ---------------- control loop ----------------
async def run(goal, tools, drone):
    queue, errors, step = plan(goal), 0, 0
    while queue:
        step += 1
        if step > MAX_STEPS:
            return "Aborted: step limit reached."
        action, args = queue.pop(0)
        print(f"\n[{step}] Action: {action} {args}")
        try:
            if action == "move" and not (await drone.status())["in_air"]:
                raise RuntimeError("drone is on the ground")
            obs = await tools[action][0](**args)
            print(f"    Observation: {obs}")
            errors = 0
        except Exception as e:
            errors += 1
            error = f"{type(e).__name__}: {e}"
            print(f"    Error: {error}")
            fix = reflect(error, action, args)
            if fix is None or errors >= MAX_ERRORS:
                return f"Aborted: {error}"
            print(f"    Reflection: {fix[0]}")
            if "COMMAND_DENIED" in error:
                await asyncio.sleep(10)
            queue = fix[1] + queue
    return "All steps completed."

async def main():
    demo = "--demo" in sys.argv
    goal = " ".join(a for a in sys.argv[1:] if a != "--demo") or "take off to 5 m, fly 10 m north, then land"
    try:
        plan(goal)
    except ValueError as e:
        sys.exit(str(e))
    drone = FakeDrone() if demo else PX4Drone()
    await drone.connect()
    try:
        print("\nResult:", await run(goal, make_tools(drone), drone))
    finally:  # failsafe
        if (await drone.status())["in_air"]:
            print("Failsafe: landing")
            await drone.land()

if __name__ == "__main__":
    asyncio.run(main())
