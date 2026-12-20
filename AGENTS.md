# Repository conventions

## Documentation and comments

Write documentation, Markdown, comments and docstrings in English. Keep the tone plain and direct.

- Rewrite prose only. Do not change code, identifiers, behavior, command lines, paths, numbers, metrics, dates, URLs, API names, tests, error strings or corpus strings.
- Preserve every fact, limitation, caveat and verification result, including negative results and unsupported features. Correct a claim only when the repository contradicts it.
- Prefer full sentences. Remove rhetorical negation contrasts such as `not X but Y`, `not X; it is Y`, `rather than` and `instead of` when they are stylistic. Keep factual negations such as unsupported formats or unverified parity.
- Remove defensive or self-justifying disclaimers, pre-emptive answers to unasked objections, and marketing slogans.
- Reduce parenthetical asides. Integrate required details such as units, flags or API names into the sentence; delete supplementary small print that does not carry a fact or limitation.
- Do not use bold, italics or ALL CAPS for emphasis. Avoid em dashes, double spaces after periods, slash chains, arrow chains and excessive bullets or tables.
- Use descriptive headings instead of question-and-answer headings.
- Before finishing, scan the diff for these patterns and verify that only prose changed.
