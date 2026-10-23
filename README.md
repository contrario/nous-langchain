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
  is unsigned, and signing it is a separate step outside this package.
- The recorder sees only the model and tool calls that pass through
  LangChain's callback manager. Its token counts are the provider's,
  recorded as unattested. An attempt that errors is recorded with 0
  tokens; any charge for it is not seen.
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
  extra: nous-lang and langchain-core >=1.2.22.

## Tests

    NLC_CORE_REPO=<a checkout of contrario/nous> \
    NLC_G0_B=<G0's B_chain.nous> python3 -m pytest

They need nous-lang built from contrario/nous at or after commit
37b87837 with its smt extra, plus langchain and pytest. B_chain.nous is
part of the NOUS project's G0 evidence bundle, not of this repository.

## License

MIT. See LICENSE.
