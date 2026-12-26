# Security

Report a vulnerability privately, not in a public issue:

- on GitHub, by its private form:
  https://github.com/contrario/nous-langchain/security/advisories/new
- or by mail to support@nous-lang.org.

Fixes go into the newest release on PyPI; older ones get none.

Of most interest: a run the recorder saw that finalizes with a model or
tool call missing or changed, a declaration whose .nous core reads as
another declaration, a private key written to disk, and a published file
that is not the tagged commit's (tools/check_dist.py).

README's "Known limits" and "What it is not" list what this package does
not see. A report of one of those is welcome as an ordinary issue. The
language and its checkers are in contrario/nous.
