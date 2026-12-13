// Development-only count classifier and explicit temporal roles; no general semantic quality assertion.
function parseCountFields(text,lang){
 const fail=reason=>({status:"ABSTAIN",reason});
 if(/[0-9၀-၉]\s*[.．–—~～\-\/]\s*[0-9၀-၉]|[到至]\s*[0-9၀-၉一二两三四五六七八九十]|至少|至多|大约|约莫|不少于|不超过|ခန့်|လောက်|အနည်းဆုံး|အများဆုံး/u.test(text))return fail("unsupported numeric relation");
 if(/不要|不得|禁止|不许|မပို့|မယူ|မလုပ်|မပေး/u.test(text))return fail("prohibition needs action scope");
 const zh={一:1,二:2,两:2,三:3,四:4,五:5,六:6,七:7,八:8,九:9},my={"တစ်":1,"နှစ်":2,"သုံး":3,"လေး":4,"ငါး":5,"ခြောက်":6,"ခုနစ်":7,"ရှစ်":8,"ကိုး":9};
 const nums=lang==="zh"?zh:my,ten=lang==="zh"?"十":/ဆယ့်|ဆယ်/u;
 function cardinal(s){
  if(/^[0-9၀-၉]+$/u.test(s))return Number(s.replace(/[၀-၉]/g,c=>String(c.charCodeAt(0)-0x1040)));
  if(Object.hasOwn(nums,s))return nums[s];
  const parts=s.split(ten);if(parts.length!==2)return NaN;
  return (parts[0]?nums[parts[0]]:1)*10+(parts[1]?nums[parts[1]]:0);
 }
 const clauses=text.split(lang==="zh"?/[，,。；;！？!?]|而是/u:/[၊။,;!?]|ဖြစ်ပြီး/u);
 const rows=[];
 for(const c of clauses){
  const re=lang==="zh"?/([0-9၀-၉]+|[一二两三四五六七八九十]+)\s*(个|箱|瓶|件|袋)/gu:/([0-9၀-၉]+|(?:တစ်|နှစ်|သုံး|လေး|ငါး|ခြောက်|ခုနစ်|ရှစ်|ကိုး)?(?:ဆယ့်|ဆယ်)(?:တစ်|နှစ်|သုံး|လေး|ငါး|ခြောက်|ခုနစ်|ရှစ်|ကိုး)?|တစ်|နှစ်|သုံး|လေး|ငါး|ခြောက်|ခုနစ်|ရှစ်|ကိုး)\s*(ခု|လုံး|ဘူး|ပုံး|အိတ်)/gu;
  const ms=[...c.matchAll(re)];
  if(/[0-9၀-၉]/u.test(c.replace(re,"")))return fail("unparsed digit");
  if(!ms.length)continue;
  const neg=lang==="zh"?/不是|并非|而非/u.test(c):/မဟုတ်/u.test(c);
  const flags=lang==="zh"?[/第一批|先(?:送|准备|发|交|拿|提供)/u.test(c),/剩下|其余|余下/u.test(c),/第二批|再(?:送|发|交|准备)|随后/u.test(c)]:[/ပထမအသုတ်|အရင်/u.test(c),/ကျန်/u.test(c),/ဒုတိယအသုတ်|ပြီးမှ|နောက်မှ|ထို့နောက်/u.test(c)];
  if(ms.length>1&&(neg||flags.some(Boolean)))return fail("ambiguous scoped count");
  if(flags.filter(Boolean).length>1)return fail("multiple temporal roles");
  for(const m of ms){
   const n=cardinal(m[1]);if(!Number.isSafeInteger(n)||n<0)return fail("unsupported cardinal");
   const u=lang==="zh"?({个:"GENERIC",件:"GENERIC",箱:"BOX",瓶:"BOTTLE",袋:"BAG"})[m[2]]:({ခု:"GENERIC",ဘူး:"BOTTLE",ပုံး:"BOX",အိတ်:"BAG",လုံး:/သေတ္တာ/u.test(c)?"BOX":"UNKNOWN"})[m[2]];
   rows.push({value:n,polarity:neg?"REJECTED":"ASSERTED",unit:u,stage:flags[0]?"FIRST":flags[1]?"REMAINDER":flags[2]?"NEXT":"UNMARKED"});
  }
 }
 return rows.length?{status:"PARSED",rows}:fail("no supported quantity");
}
function evaluate(f){
 const a=parseCountFields(f.source,f.dir==="zh-my"?"zh":"my"),b=parseCountFields(f.target,f.dir==="zh-my"?"my":"zh");
 const out=(status,reason)=>({id:f.id,expected:f.expected,status,reason,source:a,target:b});
 if(a.status!=="PARSED"||b.status!=="PARSED")return out("ABSTAIN","unsupported parse");
 const sorted=(r,keys)=>r.map(v=>keys.map(k=>v[k]).join(":")).sort().join("|");
 const k=["value","polarity"];
 if(sorted(a.rows,k)!==sorted(b.rows,k))return out("CONFLICT","value/polarity multiset");
 if([...a.rows,...b.rows].some(z=>z.unit==="UNKNOWN"))return out("ABSTAIN","ambiguous classifier");
 if(sorted(a.rows,[...k,"unit"])!==sorted(b.rows,[...k,"unit"]))return out("CONFLICT","classifier family");
 const p=[...k,"unit"],stageKeys=[...p,"stage"];
 if(sorted(a.rows,stageKeys)!==sorted(b.rows,stageKeys)){
  if(a.rows.some(z=>z.stage==="UNMARKED")||b.rows.some(z=>z.stage==="UNMARKED"))return out("ABSTAIN","missing or unrecognized explicit temporal marker");
  return out("CONFLICT","explicit temporal role");
 }
 return out("COMPATIBLE","supported fields only; no general semantic claim");
}
const fixtures=[
  {
    "id": "regression_units",
    "dir": "zh-my",
    "source": "请送三十六瓶。",
    "target": "၃၆ ခု ပို့ပါ။",
    "expected": "CONFLICT"
  },
  {
    "id": "regression_order",
    "dir": "zh-my",
    "source": "先送十二个，再送二十四个。",
    "target": "အရင် ၂၄ ခု ပို့ပါ။ နောက်မှ ၁၂ ခု ပို့ပါ။",
    "expected": "CONFLICT"
  },
  {
    "id": "regression_missing_order",
    "dir": "zh-my",
    "source": "先送十二个，再送二十四个。",
    "target": "၂၄ ခု၊ ၁၂ ခု။",
    "expected": "ABSTAIN"
  },
  {
    "id": "regression_reordered_polarity",
    "dir": "zh-my",
    "source": "要二十四个，不是四十二个。",
    "target": "၄၂ ခု မဟုတ်ပါ။ ၂၄ ခု ဖြစ်ပါတယ်။",
    "expected": "COMPATIBLE"
  },
  {
    "id": "regression_swapped_polarity",
    "dir": "zh-my",
    "source": "要二十四个，不是四十二个。",
    "target": "၂၄ ခု မဟုတ်ပါ။ ၄၂ ခု ဖြစ်ပါတယ်။",
    "expected": "CONFLICT"
  },
  {
    "id": "regression_missing_stage",
    "dir": "zh-my",
    "source": "先送十二个，剩下十二个。",
    "target": "၁၂ ခု ပို့ပါ။ ကျန် ၁၂ ခု။",
    "expected": "ABSTAIN"
  },
  {
    "id": "new_bottles",
    "dir": "my-zh",
    "source": "ရေ ၃၆ ဘူး ပို့ပါ။",
    "target": "请送三十六瓶水。",
    "expected": "COMPATIBLE"
  },
  {
    "id": "new_bags",
    "dir": "zh-my",
    "source": "请准备八袋。",
    "target": "၈ အိတ် ပြင်ဆင်ပါ။",
    "expected": "COMPATIBLE"
  },
  {
    "id": "new_box_round_classifier",
    "dir": "zh-my",
    "source": "请送五箱。",
    "target": "သေတ္တာ ၅ လုံး ပို့ပါ။",
    "expected": "COMPATIBLE"
  },
  {
    "id": "new_ambiguous_round_classifier",
    "dir": "zh-my",
    "source": "请送五箱。",
    "target": "၅ လုံး ပို့ပါ။",
    "expected": "ABSTAIN"
  },
  {
    "id": "new_unit_swap_same_values",
    "dir": "zh-my",
    "source": "需要三瓶、五袋。",
    "target": "၃ အိတ်၊ ၅ ဘူး။",
    "expected": "CONFLICT"
  },
  {
    "id": "new_unit_swap_reordered",
    "dir": "my-zh",
    "source": "၃ ဘူး၊ ၅ အိတ်။",
    "target": "五袋，三瓶。",
    "expected": "COMPATIBLE"
  },
  {
    "id": "new_first_next",
    "dir": "my-zh",
    "source": "အရင် ၁၂ ခု ပို့ပါ။ နောက်မှ ၂၄ ခု ပို့ပါ။",
    "target": "先送十二个，再送二十四个。",
    "expected": "COMPATIBLE"
  },
  {
    "id": "new_temporal_reorder",
    "dir": "my-zh",
    "source": "နောက်မှ ၂၄ ခု ပို့ပါ။ အရင် ၁၂ ခု ပို့ပါ။",
    "target": "先送十二个，再送二十四个。",
    "expected": "COMPATIBLE"
  },
  {
    "id": "new_remaining_swap",
    "dir": "zh-my",
    "source": "第一批八箱，剩下十箱。",
    "target": "ပထမအသုတ် သေတ္တာ ၁၀ လုံး။ ကျန် သေတ္တာ ၈ လုံး။",
    "expected": "CONFLICT"
  },
  {
    "id": "new_quantity_duplication",
    "dir": "my-zh",
    "source": "အရင် ၈ ခု။ ကျန် ၈ ခု။",
    "target": "先送八个。",
    "expected": "CONFLICT"
  },
  {
    "id": "new_negated_two_counts",
    "dir": "my-zh",
    "source": "၂၄ ခု ၄၂ ခု မဟုတ်ပါ။",
    "target": "二十四个，不是四十二个。",
    "expected": "ABSTAIN"
  },
  {
    "id": "new_range",
    "dir": "zh-my",
    "source": "三到五瓶。",
    "target": "၃ ဘူး။",
    "expected": "ABSTAIN"
  },
  {
    "id": "new_decimal",
    "dir": "my-zh",
    "source": "၃.၅ ဘူး။",
    "target": "三瓶。",
    "expected": "ABSTAIN"
  },
  {
    "id": "new_prohibition",
    "dir": "zh-my",
    "source": "不要送五箱。",
    "target": "သေတ္တာ ၅ လုံး ပို့ပါ။",
    "expected": "ABSTAIN"
  },
  {
    "id": "new_approx",
    "dir": "my-zh",
    "source": "၃၆ ခုလောက်။",
    "target": "三十六个。",
    "expected": "ABSTAIN"
  },
  {
    "id": "new_identifier",
    "dir": "zh-my",
    "source": "订单A123，送五箱。",
    "target": "သေတ္တာ ၅ လုံး။",
    "expected": "ABSTAIN"
  },
  {
    "id": "new_unrecognized_phase",
    "dir": "my-zh",
    "source": "အရင် ၅ ခု။ ကျန် ၇ ခု။",
    "target": "五个，七个。",
    "expected": "ABSTAIN"
  },
  {
    "id": "new_two_counts_scoped",
    "dir": "zh-my",
    "source": "先送三瓶五箱。",
    "target": "အရင် ၃ ဘူး။ သေတ္တာ ၅ လုံး။",
    "expected": "ABSTAIN"
  },
  {
    "id": "new_cardinal_malformed",
    "dir": "zh-my",
    "source": "二三十个。",
    "target": "၃၀ ခု။",
    "expected": "ABSTAIN"
  },
  {
    "id": "new_word_cardinal",
    "dir": "my-zh",
    "source": "ရေ သုံးဆယ့်ခြောက်ဘူး ပို့ပါ။",
    "target": "请送三十六瓶水。",
    "expected": "COMPATIBLE"
  },
  {
    "id": "new_noun_change_same_classifier",
    "dir": "zh-my",
    "source": "请送五瓶水。",
    "target": "ဆီ ၅ ဘူး ပို့ပါ။",
    "expected": "CONFLICT"
  },
  {
    "id": "new_action_change_same_fields",
    "dir": "zh-my",
    "source": "请购买五瓶水。",
    "target": "ရေ ၅ ဘူး ပို့ပါ။",
    "expected": "CONFLICT"
  },
  {
    "id": "new_unknown_stage_word",
    "dir": "zh-my",
    "source": "明天送五瓶。",
    "target": "ရေ ၅ ဘူး ပို့ပါ။",
    "expected": "CONFLICT"
  },
  {
    "id": "new_classifier_alias",
    "dir": "my-zh",
    "source": "စာအုပ် ၅ ခု။",
    "target": "五件商品。",
    "expected": "CONFLICT"
  }
];
const rows=fixtures.map(evaluate),metrics={total:rows.length,correct:rows.filter(r=>r.status===r.expected).length,byStatus:{},wrong:rows.filter(r=>r.status!==r.expected).map(r=>r.id)};for(const s of ['COMPATIBLE','CONFLICT','ABSTAIN'])metrics.byStatus[s]={expected:rows.filter(r=>r.expected===s).length,actual:rows.filter(r=>r.status===s).length,correct:rows.filter(r=>r.status===s&&r.expected===s).length};console.log(JSON.stringify({scope:'LIMITED_COUNT_FIELDS_V2',rows,metrics},null,2));
