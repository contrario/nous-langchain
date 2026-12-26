# Changelog

## 0.3.0 (2026-12-26)

Runs that 0.2.0 recorded with a model call missing are refused in one
more case, so read this before upgrading.

- Refused, 74: a model call of the run that did not reach the recorder,
  as one given callbacks of its own or made in a thread a node starts
  itself. 0.2.0 returned a trace without it, which core then checked and
  certified as conforming. To have the call recorded, pass it the node's
  config.
- `NousRecorder.unmatched_calls` counts the model calls LangChain made in
  the process during the run that the recorder did not get and cannot tie
  to the run. They may be other work and are not refused.
- From the first recorded run on, one handler of this package is in every
  LangChain model call of the process. It keeps ids, no content.
- tools/check_dist.py names the commit it compared with; given an
  annotated tag, 0.2.0's printed the id of the tag object.
- README: a thread that keeps another run's context, as a pool shared by
  two runs on CPython 3.14 with thread_inherit_context.

## 0.2.0 (2026-12-26)

Runs that 0.1.1 recorded are refused in three cases, so read this before
upgrading.

- Refused, 70: a recorder that saw no run, as one left out of the run's
  callbacks. 0.1.1 returned an empty trace, which core then checked and
  certified as conforming.
- Refused, 71: a second run on one recorder, a batch included. Make a
  recorder for each run. A resume of the same run on its thread, after an
  interrupt or a breakpoint, is not a second run: pass it the same
  recorder.
- Refused, 73: an application's own pricing.py or trace_recorder.py found
  in place of core's, where nous-lang is installed from a wheel.
- langgraph 1.3 is accepted: >=1.2.16,<1.4, with langgraph-prebuilt
  >=1.1.0,<1.3. langchain 1.6 and later need it.
- `NousRecorder.from_manifest` builds a recorder from the manifest that
  `nous verify` wrote. It refuses, 72, a manifest it cannot read, one
  whose signature does not verify, and one whose verdict is not that the
  bound holds.
- The package carries type information (py.typed).
- The wheel and the sdist are built twice from the tagged commit with
  tools pinned by hash, and published only if the two builds match.
  tools/check_dist.py compares published files with the commit.
- README: a model call from a thread a node starts itself is not seen;
  how to price a dated model id; core's reasoning multiplier on recorded
  tokens ended with nous-lang 13.0.0, which 0.1.1's README does not say.

## 0.1.1 (2026-12-21)

- Tests only: the seal-flow tests read a fixed date, so 0.1.1's own suite
  does not fail as core's prices age. The package's code is 0.1.0's.

## 0.1.0 (2026-12-08)

- First release: the declaration writer, the recorder and
  tools/nlc_seal.py.
