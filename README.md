# nous-langchain

Status: 0.0.1, unreleased. Not on PyPI.

This package writes a NOUS declaration from a compiled LangGraph graph
and the numbers its user declares: for each model-calling node, a
model, a tier and its input and output token bounds; for the world, a
cost cap and max_ticks. The tool names on the graph's ToolNodes become
the world's declared events.

Core NOUS, the nous-lang package (github.com/contrario/nous), reads the
.nous file this package writes. Its Z3 leg checks that the declared
worst case fits the cap before a run, and its conformance check
compares a recorded run with the same spec after it. This package does
neither of those things; it writes the declaration.

## What it is not

- The written file is a declaration for the cost obligation and for
  conformance. It holds souls and no nervous_system, and NOUS never
  runs it.
- It reads no graph topology. A compiled LangGraph graph can draw an
  edge a run does not take.
- It does not see a tool called inside a node function, a subgraph
  invoked inside a function, or a tool a middleware swaps per request.
  A recorded tool call outside the declared events is refused by
  core's conformance check.
- Every heal block it writes is empty: core's validator requires the
  block, and no recovery is declared.
- A name it cannot write as a NOUS identifier is refused, never
  renamed or escaped.
- The recorder holds no key and signs nothing: the envelope it returns
  is unsigned. tools/nlc_seal.py, outside the installed package, seals
  it in a separate process and stores no key.
- The recorder sees only the model and tool calls that pass through
  LangChain's callback manager. Its token counts are the provider's,
  recorded as unattested. An attempt that errors is recorded with 0
  tokens; any charge for it is not seen.
- The recorder names a model call's model from the request: LangChain's
  ls_model_name and the call's invocation parameters. It does not read
  the model the provider reports serving. A call the provider serves
  with another model is recorded under the requested one, and core's
  conformance check does not see the difference.
- The recorder records no prompt, completion, tool argument or tool
  output.

## Modules

- `nous_langchain.serialize`: a compiled graph and the declarations to
  JSON. Needs langgraph >=1.2.16,<1.3.
- `nous_langchain.emit`: that JSON to .nous, standard library only.

      python3 -I -m nous_langchain.emit IN.json OUT.nous

  Exit 0 written, 2 refused (nothing written), 64 usage.
- `nous_langchain.record`: a LangChain callback handler that records a
  run into core's TraceEnvelope (one llm_call per model call, one
  tool_call per tool call) and returns it unsigned. Needs the `record`
  extra: nous-lang >=7.0.0 and langchain-core >=1.2.22.

## Recording and sealing a run

Each step is its own process. The first needs LangChain; the others
need only nous-lang.

1. Record. Pass a `NousRecorder` in the run's callbacks, built from the
   declaration and the three digests of the spec core derives from its
   .nous. After the run, `finalize()` returns the unsigned envelope;
   write it as `json.dumps(envelope.persisted_dict(), indent=2)`, the
   form core's runner writes.
2. Seal, in a venv of nous-lang:

       python3 -I tools/nlc_seal.py run.json run.sealed.json

   It seals the trace's canonical body with a key made in memory for
   this run, as core's runner seals its own traces, writes the sealed
   trace in core's persisted form and stores no key. Exit 0 sealed, 2
   refused (nothing written), 64 usage.
3. Verify, against the manifest `nous verify X.nous --smt` wrote:

       nous conformance verify run.sealed.json --manifest m.json \
           --prices P.toml --source X.nous

4. Certify, under the operator's key:

       nous conformance certify run.sealed.json --manifest m.json \
           --prices P.toml --source X.nous --out conformance.json

The seal shows that a trace is unchanged since it was sealed, against
the key the trace carries; it names no party. Core checks a trace and a
certificate against the keys they carry and pins neither.

## Tests

    NLC_CORE_REPO=<a checkout of contrario/nous> \
    NLC_G0_B=<G0's B_chain.nous> python3 -m pytest

They need nous-lang 7.0.0 or later with its smt extra, and the `test`
extra (pytest, langchain, langchain-anthropic, langchain-openai,
langchain-aws). B_chain.nous is part of the NOUS project's G0 evidence
bundle, not of this repository.

## License

MIT. See LICENSE.
