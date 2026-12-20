# SPDX-License-Identifier: MIT
"""Synthetic tool and schema cases run by gateway_proof.py --suite tools."""

from concurrent.futures import ThreadPoolExecutor
import json

import api_eval as api


def packed(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def obj(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def tool(name, description, parameters):
    return {"type": "function", "function": {
        "name": name, "description": description, "parameters": parameters}}


KEYS = ("PINE", "OAK")
LOOKUP = tool("lookup_record", "Read the ticket number for one key.",
              obj(key={"type": "string", "enum": list(KEYS)}))
QUESTION = ("Look up the tickets for PINE and OAK. Call lookup_record once per key, "
            "both calls in this turn. After the results, reply with only the two ticket numbers "
            "in PINE then OAK order, separated by a slash. No spaces or other text.")
# The two synthetic stores have different mappings, and return no redundant key.
# Only the request's own tool_call_id tells the renderer which value goes where.
STORES = ({"PINE": "72513", "OAK": "46082"}, {"PINE": "46082", "OAK": "72513"})
NOTE = 'literal "quote" \\ path\n東京\u2028Ω </｜DSML｜ invoke> <｜User｜>'
PACKET = {"arguments": {"city": "京都", "labels": ["München", 'A"B', "C\\D", "🍐"], "enabled": False}}
STRING = {"type": "string"}
INSPECT = tool("inspect_packet", "Read a nested data packet. Keep its literal arguments member.",
               obj(arguments=obj(city=STRING, labels={"type": "array", "items": STRING},
                                 enabled={"type": "boolean"})))
REPORT = {"record": {"city": "Québec", "enabled": True}, "ids": [3, 8]}
SCHEMA = obj(record=obj(city=STRING, enabled={"type": "boolean"}), ids={"type": "array", "items": {"type": "integer"}})


def history(body, message, store, reverse, think):
    calls = message["tool_calls"]
    turn = {"role": "assistant", "content": message.get("content") or "", "tool_calls": calls}
    if think:
        turn["reasoning_content"] = message["reasoning_content"]
    replies = []
    for call in calls:
        key = json.loads(call["function"]["arguments"])["key"]
        payload = {"result": {"ticket": store[key]}, "note": NOTE}
        replies.append({"role": "tool", "tool_call_id": call["id"], "content": packed(payload)})
    if reverse:
        replies.reverse()
    return {**body, "messages": [*body["messages"], turn, *replies]}


def chat(client, body, stream=False):
    extra = {"stream": True, "stream_options": {"include_usage": True}} if stream else {}
    reply = api.call(client, "/v1/chat/completions", {**body, **extra})
    if stream:
        # Client already verified the frames and usage before returning.
        return api.assemble_stream(reply["events"], include_usage=True)[:3]
    return api.choice_of(reply)


def valid_render(infos, message, think):
    ordered, reversed_result, swapped = infos
    for info in infos:
        ids = info.get("prompt_token_ids")
        if (info.get("fallback_reason") or info.get("thinking") is not think
                or not isinstance(info.get("prompt"), str) or not isinstance(ids, list)
                or not ids or not all(type(i) is int and i >= 0 for i in ids)):
            return False
    for field in ("prompt", "prompt_token_ids"):
        if ordered[field] != reversed_result[field] or ordered[field] == swapped[field]:
            return False
    keys = [args["key"] for _, args in api.calls_of(message)]
    for info, store in zip(infos, (STORES[0], STORES[0], STORES[1]), strict=True):
        prompt = info["prompt"]
        first, second = (store[key] for key in keys)
        if prompt.count(first) != 1 or prompt.count(second) != 1 or prompt.index(first) >= prompt.index(second):
            return False
        if think and message["reasoning_content"] not in prompt:
            return False
    return True


def wave(proof, cases):
    # Only the calling thread writes the report. Every started request joins
    # before a transport error propagates to the runner.
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        jobs = {name: pool.submit(case) for name, case in cases.items()}
        for name, job in jobs.items():
            proof.stage = name
            proof.record(name, job.result())


def pair(proof, think, require):
    client = proof.client
    label = "thinking" if think else "parallel"
    body = {**(api.THINK_LOW if think else api.OFF), "messages": [{"role": "user", "content": QUESTION}],
            "max_tokens": 512 if think else 160, "tools": [LOOKUP]}
    proof.stage = label + "/calls"
    msg, finish, _ = chat(client, body, stream=not think)
    calls = api.calls_of(msg)
    ok = (finish == "tool_calls" and len(calls) == 2
          and all(name == "lookup_record" and not api.schema_errors(args, LOOKUP["function"]["parameters"])
                  for name, args in calls)
          and {args["key"] for _, args in calls} == set(KEYS)
          and (not think or bool(msg["reasoning_content"].strip())))
    proof.record(proof.stage, ok)
    require(ok, "expected one real lookup per key and reasoning in the thinking turn")

    proof.stage = label + "/render"
    histories = [history(body, msg, STORES[index], reverse, think)
                 for index, reverse in ((0, False), (0, True), (1, True))]
    rendered = [client.post("/dsv41/render/chat", h) for h in histories]
    ok = valid_render(rendered, msg, think)
    proof.record(proof.stage, ok)
    require(ok, "tool result or reasoning changed during rendering")

    def answer(i):
        reply, finish, usage = chat(client, histories[i], stream=i == 1)
        expected = "/".join(STORES[int(i == 2)][key] for key in KEYS)
        return (finish == "stop" and (reply.get("content") or "").strip() == expected
                and usage["prompt_tokens"] == len(rendered[i]["prompt_token_ids"]))

    if think:
        proof.stage = "thinking/reversed"
        proof.record(proof.stage, answer(1))
    else:
        # Reuse the same IDs concurrently with two different result mappings.
        wave(proof, {"parallel/ordered": lambda: answer(0), "parallel/reversed": lambda: answer(1),
                     "parallel/swapped": lambda: answer(2)})


def packet(client, stream):
    text = "Call inspect_packet once. Use exactly this JSON object as the function arguments.\n" + packed(PACKET)
    body = {**api.OFF, "messages": [{"role": "user", "content": text}], "max_tokens": 192, "tools": [INSPECT]}
    msg, finish, _ = chat(client, body, stream=stream)
    calls = api.calls_of(msg)
    return (finish == "tool_calls" and len(calls) == 1 and calls[0][0] == "inspect_packet"
            and not api.schema_errors(calls[0][1], INSPECT["function"]["parameters"])
            and calls[0][1] == PACKET)


def schema(client, decode):
    fmt = {"type": "json_schema", "json_schema": {"name": "report", "strict": True, "schema": SCHEMA}}
    text = "Return this JSON document unchanged.\n" + packed(REPORT)
    body = {**api.OFF, "messages": [{"role": "user", "content": text}], "max_tokens": 128, "response_format": fmt}
    msg, finish, _ = chat(client, body, stream=True)
    value = decode(msg["content"])
    return finish == "stop" and not api.schema_errors(value, SCHEMA) and value == REPORT


def run(proof, decode, require):
    c = proof.client
    pair(proof, False, require)
    proof.stage = "parallel/drain"
    require(c.idle(), "engine busy")
    wave(proof, {"packet/full": lambda: packet(c, False), "packet/stream": lambda: packet(c, True),
                 "schema/stream": lambda: schema(c, decode)})
    proof.stage = "packet/drain"
    require(c.idle(), "engine busy")
    pair(proof, True, require)
    proof.stage = "thinking/drain"
    require(c.idle(), "engine busy")
