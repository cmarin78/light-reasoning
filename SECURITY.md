# Security policy

## Supported versions

Security fixes land on `main`. Older branches and forks are not supported.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use GitHub's
private reporting instead: go to the repository's **Security** tab and open a
private advisory (*Report a vulnerability*). Include:

- the affected version or commit,
- a minimal reproduction or the exact command sequence,
- the impact you observed (data loss, sandbox escape, secret exposure...),
- any suggested fix.

You will get an acknowledgement and a coordinated disclosure when a fix is
available. Credit is given in the advisory unless you prefer to stay
anonymous.

## Threat model and known limits

Synap is a local-first, single-user system: the gateway, the model servers
and the databases are meant to run on the user's own machine.

- **Do not expose the gateway to an untrusted network** without putting an
  authenticating reverse proxy in front of it. It has no built-in
  authentication.
- Tool execution is bounded by guardrails and sandboxing where documented,
  but it is not a hardened multi-tenant sandbox.
- Prompt injection is an open problem: the system states its instruction
  hierarchy and refuses to echo its protocol, but a sufficiently crafted user
  message can still influence the model. Treat tool execution on untrusted
  content as untrusted.
- The models are local and may be small: hallucination is a quality bug, not a
  security bug.

## In scope

- Path traversal or writes outside the authorized workspace.
- Sandbox escapes or command injection through the tool layer.
- Leakage of the system protocol or of user data stored outside the intended
  scope.
- Denial of service on the gateway or the storage layer.

## Out of scope

- Incorrect or outdated model answers (open a normal issue).
- Issues that require an already-compromised host or root access.
- Misconfiguration of a third-party model server, proxy or reverse tunnel.
