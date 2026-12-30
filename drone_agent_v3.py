"""ReAct + Reflection agent for a PX4 drone. No agent framework.

Offline test : python3 drone_agent.py --demo
Real sim     : Ollama running with qwen2.5      (needs: pip install mavsdk)
               python3 drone_agent.py "take off to 5 m, fly 10 m north, land"
"""
import ast, asyncio, json, math, operator, os, sys, urllib.request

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

# ---------------- LLM ----------------
def ollama(system, prompt):
    body = {"model": os.getenv("MODEL", "qwen2.5"), "stream": False,
            "options": {"temperature": 0, "num_ctx": 8192},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": prompt}]}
    if not system.startswith("REFLECT"):
        names = ["weather", "status", "calculate", "takeoff", "move", "land", "finish"]
        args = {"altitude": {"type": "number"}, "north_m": {"type": "number"},
                "east_m": {"type": "number"}, "expression": {"type": "string"}}
        body["format"] = {"type": "object", "required": ["thought", "action", "args"],
            "properties": {"thought": {"type": "string"},
                           "action": {"type": "string", "enum": names},
                           "args": {"type": "object", "properties": args}}}
    host = os.getenv("OLLAMA_URL", "http://localhost:11434")
    j = http_json(host + "/api/chat", body, {"content-type": "application/json"})
    return j["message"]["content"]

def scripted():
    """Fake LLM for --demo: moves before takeoff to trigger reflection."""
    steps = iter([
        {"thought": "Fly north", "action": "move", "args": {"north_m": 10, "east_m": 0}},
        {"thought": "Take off first", "action": "takeoff", "args": {"altitude": 5}},
        {"thought": "Retry move", "action": "move", "args": {"north_m": 10, "east_m": 0}},
        {"thought": "Land", "action": "land", "args": {}},
        {"thought": "Done", "final": "Flew the mission and landed."}])
    def llm(system, prompt):
        if system.startswith("REFLECT"):
            return "The drone was on the ground. Take off before moving."
        return json.dumps(next(steps))
    return llm

# ---------------- ReAct loop + reflection ----------------
def parse(text):
    start = text.find("{")
    if start < 0:
        raise ValueError("reply contained no JSON object")
    return json.JSONDecoder().raw_decode(text[start:])[0]

async def run(goal, llm, tools):
    listing = "\n".join(f"- {n}({a})" for n, (_, a) in tools.items())
    system = f"""You control a simulated drone using ReAct. Tools:
{listing}
Reply with ONE JSON object only, either
{{"thought": "...", "action": "tool", "args": {{}}}}  or  {{"thought": "...", "final": "..."}}
Do each step of the goal once, in order. Never repeat a step that succeeded.
After landing, reply with "final" immediately."""
    history, errors, done = [f"Goal: {goal}"], 0, set()
    for step in range(1, MAX_STEPS + 1):
        reply, action = "", None
        try:
            reply = await asyncio.to_thread(llm, system, "\n".join(history))
            msg = parse(reply)
            print(f"\n[{step}] Thought: {msg.get('thought')}")
            if msg.get("action") == "finish":
                msg["final"] = msg.get("thought")
            if "final" in msg:
                return msg["final"]
            action, args = msg["action"], msg.get("args", {})
            print(f"    Action: {action} {args}")
            if action in ("takeoff", "land") and action in done:
                raise RuntimeError(f"{action} already succeeded. If the goal is met, reply with final")
            obs = await tools[action][0](**args)
            done.add(action)
            print(f"    Observation: {obs}")
            history += [f"Action: {action} {json.dumps(args)}", f"Observation: {obs}",
                        f"Succeeded so far: {sorted(done)}. Do the NEXT step of the goal, or finish."]
            errors = 0
        except Exception as e:
            errors += 1
            error = f"{type(e).__name__}: {e}"
            print(f"    Error: {error}")
            if errors >= MAX_ERRORS:
                return f"Aborted after {errors} errors in a row. Last: {error}"
            history += [f"Failed: {action or reply[:200]} -> {error}"]
            try:  # reflection: diagnose the failure before the next action
                lesson = await asyncio.to_thread(llm,
                    "REFLECT: in 2 sentences, say why this failed and which listed tool to use next. You cannot change code. "
                    f"Tools:\n{listing}", "\n".join(history))
                print(f"    Reflection: {lesson}")
                history.append(f"Reflection: {lesson}")
            except Exception as re_err:
                print(f"    Reflection unavailable: {re_err}")
                await asyncio.sleep(2)
    return "Aborted: step limit reached."

async def main():
    demo = "--demo" in sys.argv
    goal = " ".join(a for a in sys.argv[1:] if a != "--demo") or "Take off to 5 m, fly 10 m north, then land."
    drone = FakeDrone() if demo else PX4Drone()
    await drone.connect()
    try:
        print("\nResult:", await run(goal, scripted() if demo else ollama, make_tools(drone)))
    finally:  # failsafe: never leave the drone in the air
        if (await drone.status())["in_air"]:
            print("Failsafe: landing")
            await drone.land()

if __name__ == "__main__":
    asyncio.run(main())
