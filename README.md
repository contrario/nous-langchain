# nous-langchain

Status: 0.3.0, alpha.

    pip install nous-langchain              # the declaration writer
    pip install "nous-langchain[record]"    # with the recorder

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
- The declaration lists the tools on the graph's ToolNodes and the
  model-calling nodes the user declares, and nothing else: not a tool
  called inside a node function, a subgraph invoked inside a function,
  or a tool a middleware swaps per request. The recorder refuses to
  finalize a run with a tool call whose name is not among the declared
  events, the empty list included (69), or with a model call made
  inside a nested graph (65).
- Every heal block it writes is empty: core's validator requires the
  block, and no recovery is declared.
- A name it cannot write as a NOUS identifier is refused, never
  renamed or escaped.
- A value core would read back as another value is refused: a model id
  with a part that starts with 0 and another digit, as dated snapshot
  ids do (gpt-5-mini-2025-08-07 is read as gpt-5-mini-2025-8-7, another
  model), and a cost_cap that core's float reads as another number.
- The recorder holds no key and signs nothing: the envelope it returns
  is unsigned. tools/nlc_seal.py, outside the installed package, seals
  it in a separate process and stores no key.
- The recorder sees only the model and tool calls that pass through
  LangChain's callback manager. Its token counts are the provider's,
  recorded as unattested. An attempt that errors in LangChain is
  recorded with 0 tokens and counts as a tick; any charge for it is not
  seen. Attempts the provider's client retries inside one call are not
  recorded at all: ChatOpenAI and ChatAnthropic retry twice by default,
  and an attempt that timed out may still have run at the provider. To
  have every attempt recorded, set the model's max_retries to 0 and
  retry with LangChain's ModelRetryMiddleware.
- LangChain hands the recorder a model call only with the run's
  callbacks. A call given callbacks of its own, or made in a thread a
  node starts itself, does not reach it. Finalize refuses such a run
  (74) when the call carries the context of one of the run's nodes, or
  when it started while a node ran and that node returned its answer. To
  have the call recorded, pass it the node's config:
  `model.invoke(messages, config)`, in a thread too.
- A call without that context whose answer no node returned is not
  refused: it may be the run's or other work of the process.
  `recorder.unmatched_calls` counts such calls, those that carry another
  graph's context excepted. A model call LangChain does not make, as
  through a provider's own SDK, or one another process makes, is not
  seen, and nothing shows that it is missing.
- To look for missed calls, the recorder puts one handler into every
  LangChain model call of the process from its first recorded run on. It
  keeps run ids and message ids, no content. It runs in the recorder's
  own process and is no independent record.
- A recorder left out of the run's callbacks altogether is refused at
  finalize (70).
- One recorder records one run. A second one, a batch included, is
  refused at finalize (71). A resume of the same run on its thread,
  after an interrupt or a breakpoint, is that run: pass the same
  recorder again, in the same process.
- The recorder names a model call's model from the request: LangChain's
  ls_model_name and the call's invocation parameters. It does not read
  the model the provider reports serving. A call the provider serves
  with another model is recorded under the requested one, and core's
  conformance check does not see the difference.
- The recorder records no prompt, completion, tool argument or tool
  output.

## Known limits

Each is a test in tests/test_s509_limits.py, run with nous-lang 7.0.0
and with the newest.

- Model names. The recorder prices a call under the model name its
  request used. Core's shipped price table spells some names otherwise
  (gpt-5-2 for gpt-5.2, gemini-3-1-pro) and holds no dated ids, so a
  run on gpt-5.2, gemini-3.1-pro-preview, gemini-2.5-flash or
  claude-haiku-4-5-20251001 is refused at finalize (65), not priced. To
  run on such a name, add an alias to your own copy of core's
  pricing/defaults.toml, and give that file as P.toml in every step:

  ```toml
  [models."claude-haiku-4-5-20251001"]
  alias_of = "claude-haiku-4-5"
  ```

  The declaration's mind stays claude-haiku-4-5. The alias is your
  statement that the two are priced alike; it is part of the pricing
  digest the manifest and the trace carry, so a check against a table
  without it fails.
- Module names. nous-lang installs over 100 top-level modules, among them
  pricing, parser and trace_recorder. An application directory holding
  its own pricing.py makes the recorder's import fail (ImportError) or,
  where that file defines PricingTable too, its construction (73).
- Charges outside the token count. Every recorded tool_call carries
  tool_cost "0": a tool's own charge is not seen. A provider-side tool
  handed to create_agent as a dict is not among the declared events.
  Embedding calls are not recorded.
- Streaming through a non-default base_url. langchain-openai then sends
  no stream_options unless the model has stream_usage=True; a streamed
  run has no usage and is refused at finalize (66).
- The spec digest. NousRecorder's constructor refuses, 63, a
  source_sha256 that is not the sha256 of emit's .nous for its
  declaration, but takes the smt_spec_sha256 it is given: the spec
  depends on core's version and date. A trace recorded with another
  spec digest records normally, and core's conformance then fails it at
  the binding check. NousRecorder.from_manifest takes the digests from
  the manifest instead, and refuses one whose signature does not verify
  (72) or that names another declaration or pricing table (63).
- A thread that keeps another run's context. On CPython 3.14 with
  thread_inherit_context, a thread pool shared by two runs keeps the
  first run's context. The second run is refused (74), and the first
  recorder, if not yet finalized, records the second run's call as its
  own.
- LangChain's LLM cache. A call answered from the cache is recorded as
  a full call with the cached token counts, and it uses a tick.
- Reasoning, in core before 13.0.0. Core's conformance multiplied the
  recorded output tokens by a model's reasoning multiplier: for
  deepseek-r1 (5), a call of 1000 in and 3000 out was priced 0.03355
  against 0.00715 at list rates. From 13.0.0 on it is priced 0.00715:
  the recorded tokens are the billed ones, and the multiplier belongs to
  the declared bound alone.

## Modules

- `nous_langchain.serialize`: a compiled graph and the declarations to
  JSON. Needs langgraph >=1.2.16,<1.4.
- `nous_langchain.emit`: that JSON to .nous, standard library only.

      python3 -I -m nous_langchain.emit IN.json OUT.nous

  Exit 0 written, 2 refused (nothing written), 64 usage. An input it
  cannot read (25) and an output path it cannot write (26) are refused
  too.
- `nous_langchain.record`: a LangChain callback handler that records a
  run into core's TraceEnvelope (one llm_call per model call, one
  tool_call per tool call) and returns it unsigned. Needs the `record`
  extra: nous-lang >=7.0.0 and langchain-core >=1.2.22.

## Recording and sealing a run

Each step is its own process. The first needs LangChain and Z3; the
others need only nous-lang.

Use one nous-lang version for all four steps; the manifest names it
(nous_version). The spec digest depends on it: a run recorded with
15.0.0 passes step 3 there and fails it under 16.0.0.

1. Record. The `record` extra does not install Z3, which the first
   command needs:

       pip install "nous-lang[smt]"

   Let core check the .nous and write its manifest:

       nous verify X.nous --smt --prices P.toml --manifest-out m.json

   Then build a `NousRecorder` from the declaration, the same prices and
   that manifest, and pass it in the run's callbacks. After the run,
   `finalize()` returns the unsigned envelope; it is written here in the
   form core's runner writes:

   ```python
   import json
   from pathlib import Path

   from pricing import load_pricing
   from nous_langchain.record import NousRecorder

   recorder = NousRecorder.from_manifest(
       Path("X.json").read_bytes(), load_pricing(Path("P.toml")),
       Path("m.json").read_text())
   graph.invoke(inputs, {"callbacks": [recorder]})
   envelope = recorder.finalize()
   Path("run.json").write_text(
       json.dumps(envelope.persisted_dict(), indent=2))
   ```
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
the key the trace carries; it names no party. nlc_seal.py makes a new
key for every run, so a trace edited after the run and sealed again
passes step 3 as the original does. Pinned to the operator's key, the
--expect-signer option of core's conformance verify refuses a trace
nlc_seal.py sealed, whose key is not the operator's. The certificate
of step 4 is signed under the operator's manifest key; it evidences the
operator's commitment to a trace, not that the trace is the run. By
default core checks a trace and a certificate against the keys they
carry and pins neither.

## The published files

The release workflow builds the wheel and the sdist from the tagged
commit twice, and publishes only if the two builds match byte for byte.
From 0.2.0 on, a release's two files, downloaded into one directory, can
be compared with the commit in a checkout of this repository:

    python3 -I tools/check_dist.py DIR v0.2.0

It needs the packaging library, extracts nothing and names the first
kind of difference it finds.

## Tests

    NLC_CORE_REPO=<a checkout of contrario/nous> python3 -m pytest

They need nous-lang 7.0.0 or later with its smt extra, and the `test`
extra (pytest, langchain, langchain-anthropic, langchain-openai,
langchain-aws). tests/fixtures/B_chain.nous is G0's program from the
NOUS project's evidence bundle; the tests check its sha256 before they
read it. The seal-flow tests run core's CLI with the date core reads
for pricing staleness and model removal set to 2026-10-23, so they do
not depend on the day they run.

## License

MIT. See LICENSE.
