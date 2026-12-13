// CPU-only metadata contract, not GPU or model inference.
function lookup(rows,arm){
 const hits=rows.filter(r=>r.arm===arm);
 if(hits.length!==1)throw Error("exact arm identity requires one matching row");
 const n=hits[0].generated_tokens;
 if(!Number.isSafeInteger(n)||n<=0)throw Error("invalid generated token count");
 return n;
}
function previous(rows,arm){return rows.find(r=>r.arm===arm.replace(/^T01_/,"")).generated_tokens}
function attempt(fn,t){try{return fn(t.rows,t.arm)}catch(e){return "REJECT"}}
const tests=[
  {
    "id": "b03_BASE",
    "rows": [
      {
        "arm": "BASE",
        "generated_tokens": 448,
        "capped": true
      },
      {
        "arm": "NGRAM",
        "generated_tokens": 448,
        "capped": true
      },
      {
        "arm": "HIERARCHICAL",
        "generated_tokens": 448,
        "capped": true
      }
    ],
    "arm": "BASE",
    "expected": 448
  },
  {
    "id": "b03_NGRAM",
    "rows": [
      {
        "arm": "BASE",
        "generated_tokens": 448,
        "capped": true
      },
      {
        "arm": "NGRAM",
        "generated_tokens": 448,
        "capped": true
      },
      {
        "arm": "HIERARCHICAL",
        "generated_tokens": 448,
        "capped": true
      }
    ],
    "arm": "NGRAM",
    "expected": 448
  },
  {
    "id": "b03_HIERARCHICAL",
    "rows": [
      {
        "arm": "BASE",
        "generated_tokens": 448,
        "capped": true
      },
      {
        "arm": "NGRAM",
        "generated_tokens": 448,
        "capped": true
      },
      {
        "arm": "HIERARCHICAL",
        "generated_tokens": 448,
        "capped": true
      }
    ],
    "arm": "HIERARCHICAL",
    "expected": 448
  },
  {
    "id": "b05_BASE",
    "rows": [
      {
        "arm": "BASE",
        "generated_tokens": 440,
        "capped": false
      },
      {
        "arm": "T01_CE",
        "generated_tokens": 426,
        "capped": false
      },
      {
        "arm": "T01_ERROR_CE",
        "generated_tokens": 433,
        "capped": false
      }
    ],
    "arm": "BASE",
    "expected": 440
  },
  {
    "id": "b05_T01_CE",
    "rows": [
      {
        "arm": "BASE",
        "generated_tokens": 440,
        "capped": false
      },
      {
        "arm": "T01_CE",
        "generated_tokens": 426,
        "capped": false
      },
      {
        "arm": "T01_ERROR_CE",
        "generated_tokens": 433,
        "capped": false
      }
    ],
    "arm": "T01_CE",
    "expected": 426
  },
  {
    "id": "b05_T01_ERROR_CE",
    "rows": [
      {
        "arm": "BASE",
        "generated_tokens": 440,
        "capped": false
      },
      {
        "arm": "T01_CE",
        "generated_tokens": 426,
        "capped": false
      },
      {
        "arm": "T01_ERROR_CE",
        "generated_tokens": 433,
        "capped": false
      }
    ],
    "arm": "T01_ERROR_CE",
    "expected": 433
  },
  {
    "id": "legacy_alias_only",
    "rows": [
      {
        "arm": "CE",
        "generated_tokens": 426
      }
    ],
    "arm": "T01_CE",
    "expected": "REJECT"
  },
  {
    "id": "duplicate_exact",
    "rows": [
      {
        "arm": "BASE",
        "generated_tokens": 440,
        "capped": false
      },
      {
        "arm": "T01_CE",
        "generated_tokens": 426,
        "capped": false
      },
      {
        "arm": "T01_ERROR_CE",
        "generated_tokens": 433,
        "capped": false
      },
      {
        "arm": "T01_CE",
        "generated_tokens": 426,
        "capped": false
      }
    ],
    "arm": "T01_CE",
    "expected": "REJECT"
  },
  {
    "id": "missing_exact",
    "rows": [
      {
        "arm": "BASE",
        "generated_tokens": 448,
        "capped": true
      },
      {
        "arm": "NGRAM",
        "generated_tokens": 448,
        "capped": true
      },
      {
        "arm": "HIERARCHICAL",
        "generated_tokens": 448,
        "capped": true
      }
    ],
    "arm": "T01_ERROR_CE",
    "expected": "REJECT"
  },
  {
    "id": "zero_count",
    "rows": [
      {
        "arm": "BASE",
        "generated_tokens": 0
      }
    ],
    "arm": "BASE",
    "expected": "REJECT"
  },
  {
    "id": "invalid_count",
    "rows": [
      {
        "arm": "BASE",
        "generated_tokens": 2.5
      }
    ],
    "arm": "BASE",
    "expected": "REJECT"
  },
  {
    "id": "ambiguous_alias",
    "rows": [
      {
        "arm": "BASE",
        "generated_tokens": 440,
        "capped": false
      },
      {
        "arm": "T01_CE",
        "generated_tokens": 426,
        "capped": false
      },
      {
        "arm": "T01_ERROR_CE",
        "generated_tokens": 433,
        "capped": false
      },
      {
        "arm": "CE",
        "generated_tokens": 999
      }
    ],
    "arm": "T01_CE",
    "expected": 426
  }
];
const rows=tests.map(t=>({id:t.id,expected:t.expected,previous:attempt(previous,t),exact:attempt(lookup,t)}));console.log(JSON.stringify(rows,null,2));
