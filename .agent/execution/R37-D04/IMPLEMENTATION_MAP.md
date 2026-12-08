# Map

Implement, inside docs/research/r37/d04/, one compatibility gate that rebuilds every request from the pinned corpus and tokenizer, one generator per arm that drives the pinned llama-server under the shared lease with a validated resumable journal, one scorer that applies the frozen chrF++, paired-bootstrap and resource definitions, and one blinded-review binder. Persist every raw request and response on the V100 host. Publish the unit-tested exact sources first, then run the gate, the three arms, scoring, the blinded review and the terminal binding in that order.
