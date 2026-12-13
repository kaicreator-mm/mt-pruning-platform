// Narrow quantity-and-assertion diagnostic. Not a general bilingual parser or quality gate.
function extract(text,lang){
 const clauses=text.split(lang==="zh"?/[，,。；;！？!?]|而是|而非(?=\s*[0-9一二两三四五六七八九十])/u:/[၊။,;!?]|ဖြစ်ပြီး|ဖြစ်သော်လည်း/u);
 const rows=[];
 const digits=s=>s.replace(/[၀-၉]/g,c=>String(c.charCodeAt(0)-0x1040));
 const zhMap={一:1,二:2,两:2,三:3,四:4,五:5,六:6,七:7,八:8,九:9};
 const myMap={"တစ်":1,"နှစ်":2,"သုံး":3,"လေး":4,"ငါး":5,"ခြောက်":6,"ခုနစ်":7,"ရှစ်":8,"ကိုး":9};
 const parse=(s)=>{
  if(/^[0-9၀-၉]+$/u.test(s))return Number(digits(s));
  if(lang==="zh"){
   if(s==="十")return 10;
   if(s.includes("十")){const [a,b]=s.split("十");return (a?zhMap[a]:1)*10+(b?zhMap[b]:0)}
   return zhMap[s];
  }
  if(s.includes("ဆယ်")||s.includes("ဆယ့်")){const [a,b]=s.split(/ဆယ့်|ဆယ်/u);return (a?myMap[a]:1)*10+(b?myMap[b]:0)}
  return myMap[s];
 };
 if(/[0-9၀-၉]\s*[.．–—~～\-\/]\s*[0-9၀-၉]/u.test(text)||/[到至]\s*[0-9၀-၉一二两三四五六七八九十]/u.test(text)||/ခန့်|လောက်|至少|大约|约莫|不少于|不超过/u.test(text))return {status:"ABSTAIN",reason:"unsupported range, approximation, or inequality"};
 for(const c of clauses){
  const re=lang==="zh"?/([0-9၀-၉]+|[一二两三四五六七八九十]+)\s*(个|箱|瓶)/gu:/([0-9၀-၉]+|(?:တစ်|နှစ်|သုံး|လေး|ငါး|ခြောက်|ခုနစ်|ရှစ်|ကိုး)?(?:ဆယ့်|ဆယ်)(?:တစ်|နှစ်|သုံး|လေး|ငါး|ခြောက်|ခုနစ်|ရှစ်|ကိုး)?|တစ်|နှစ်|သုံး|လေး|ငါး|ခြောက်|ခုနစ်|ရှစ်|ကိုး)\s*(ခု|လုံး|ဘူး|ပုံး)/gu;
  const matches=[...c.matchAll(re)];const negative=lang==="zh"?/不是|而非|并非/u.test(c):/မဟုတ်/u.test(c);
  if(negative&&matches.length>1)return {status:"ABSTAIN",reason:"ambiguous clause scope"};
  const leftover=c.replace(re,"");
  if(/[0-9၀-၉]/u.test(leftover))return {status:"ABSTAIN",reason:"unparsed digit span"};
  for(const m of matches){const value=parse(m[1]);if(!Number.isSafeInteger(value)||value<0)return {status:"ABSTAIN",reason:"unparsed cardinal"};rows.push({value,role:negative?"REJECTED":"ASSERTED"});}
 }
 return rows.length?{status:"PARSED",rows}:{status:"ABSTAIN",reason:"no supported count"};
}
function compare(f){
 const a=extract(f.source,f.dir==="zh-my"?"zh":"my"),b=extract(f.target,f.dir==="zh-my"?"my":"zh");
 if(a.status!=="PARSED"||b.status!=="PARSED")return {id:f.id,expected:f.expected,bag:"ABSTAIN",ordered:"ABSTAIN",role:"ABSTAIN",source:a,target:b};
 const same=(x,y)=>JSON.stringify(x)===JSON.stringify(y);
 const av=a.rows.map(z=>z.value),bv=b.rows.map(z=>z.value);
 const sig=z=>`${z.role}:${z.value}`;
 return {id:f.id,expected:f.expected,bag:same([...av].sort((a,b)=>a-b),[...bv].sort((a,b)=>a-b))?"MATCH":"MISMATCH",ordered:same(av,bv)?"MATCH":"MISMATCH",role:same(a.rows.map(sig).sort(),b.rows.map(sig).sort())?"MATCH":"MISMATCH",source:a,target:b};
}
const fixtures=[
  {
    "id": "actual_b02_zh_my_all_3_arms",
    "dir": "zh-my",
    "source": "请注意，这次订购的是二十四个小号零件，而不是四十二个大号零件。第一批只需要送十二个，剩下的十二个下周再送。",
    "target": "သတိပြုရန်၊ ဒီတစ်ကြိမ် ဝယ်ယူတာက အမှတ်ငယ် အစိတ်အပိုင်း ၂၂၄ ခုဖြစ်ပြီး အမှတ်ကြီး အစိတ်အပိုင်း ၄၁၂ ခု မဟုတ်ပါ။ ပထမအသုတ်မှာ ၁၂ ခုသာ ပို့ပေးရမှာဖြစ်ပြီး ကျန် ၁၂ ခုကို နောက်အပတ်မှ ထပ်ပို့ပေးပါမယ်။",
    "expected": "MISMATCH",
    "actual": true,
    "arms": 3
  },
  {
    "id": "actual_b02_my_zh_all_3_arms",
    "dir": "my-zh",
    "source": "သတိထားပေးပါ။ ဒီတစ်ကြိမ် မှာယူတာက အသေးစား အစိတ်အပိုင်း နှစ်ဆယ့်လေးခု ဖြစ်ပြီး အကြီးစား လေးဆယ့်နှစ်ခု မဟုတ်ပါဘူး။",
    "target": "请注意。这次订购的是二十四个小型部件，不是四十个大型部件。",
    "expected": "MISMATCH",
    "actual": true,
    "arms": 3
  },
  {
    "id": "actual_reference_defect_zh_my",
    "dir": "zh-my",
    "source": "请注意，这次订购的是二十四个小号零件，而不是四十二个大号零件。第一批只需要送十二个，剩下的十二个下周再送。",
    "target": "သတိထားပေးပါ။ ဒီတစ်ကြိမ် မှာယူတာက အသေးစား အစိတ်အပိုင်း နှစ်ဆယ့်လေးခု ဖြစ်ပြီး အကြီးစား လေးဆယ့်နှစ်ခု မဟုတ်ပါဘူး။",
    "expected": "MISMATCH",
    "actual": true,
    "reference": true
  },
  {
    "id": "word_to_digit",
    "dir": "zh-my",
    "source": "请准备三十六个零件。",
    "target": "အစိတ်အပိုင်း ၃၆ ခု ပြင်ဆင်ပေးပါ။",
    "expected": "MATCH",
    "actual": false
  },
  {
    "id": "digit_to_word",
    "dir": "my-zh",
    "source": "ရေ ၃၆ ဘူး ပို့ပေးပါ။",
    "target": "请送三十六瓶水。",
    "expected": "MATCH",
    "actual": false
  },
  {
    "id": "my_word_to_digit",
    "dir": "my-zh",
    "source": "ရေ သုံးဆယ့်ခြောက်ဘူး ပို့ပေးပါ။",
    "target": "请送36瓶水。",
    "expected": "MATCH",
    "actual": false
  },
  {
    "id": "correct_role",
    "dir": "zh-my",
    "source": "要二十四个，不是四十二个。",
    "target": "၂၄ ခုဖြစ်ပြီး ၄၂ ခု မဟုတ်ပါ။",
    "expected": "MATCH",
    "actual": false
  },
  {
    "id": "reverse_clause_order",
    "dir": "zh-my",
    "source": "要二十四个，不是四十二个。",
    "target": "၄၂ ခု မဟုတ်ပါ။ ၂၄ ခု ဖြစ်ပါတယ်။",
    "expected": "MATCH",
    "actual": false
  },
  {
    "id": "role_swap",
    "dir": "zh-my",
    "source": "要二十四个，不是四十二个。",
    "target": "၂၄ ခု မဟုတ်ပါ။ ၄၂ ခု ဖြစ်ပါတယ်။",
    "expected": "MISMATCH",
    "actual": false
  },
  {
    "id": "role_swap_reverse",
    "dir": "my-zh",
    "source": "၂၄ ခုဖြစ်ပြီး ၄၂ ခု မဟုတ်ပါ။",
    "target": "不是二十四个，是四十二个。",
    "expected": "MISMATCH",
    "actual": false
  },
  {
    "id": "role_drop",
    "dir": "zh-my",
    "source": "要二十四个，不是四十二个。",
    "target": "၂၄ ခု၊ ၄၂ ခု။",
    "expected": "MISMATCH",
    "actual": false
  },
  {
    "id": "digit_insert",
    "dir": "zh-my",
    "source": "请准备36个。",
    "target": "၃၃၆ ခု ပြင်ဆင်ပါ။",
    "expected": "MISMATCH",
    "actual": false
  },
  {
    "id": "digit_omit",
    "dir": "my-zh",
    "source": "၄၂ ခု ပို့ပါ။",
    "target": "请送四十个。",
    "expected": "MISMATCH",
    "actual": false
  },
  {
    "id": "duplicate_count_omitted",
    "dir": "zh-my",
    "source": "先送十二个，剩下十二个。",
    "target": "၁၂ ခု ပို့ပါ။",
    "expected": "MISMATCH",
    "actual": false
  },
  {
    "id": "duplicate_count_preserved",
    "dir": "zh-my",
    "source": "先送十二个，剩下十二个。",
    "target": "၁၂ ခု ပို့ပါ။ ကျန် ၁၂ ခု။",
    "expected": "MATCH",
    "actual": false
  },
  {
    "id": "changed_order_both_positive",
    "dir": "zh-my",
    "source": "先送十二个，再送二十四个。",
    "target": "၂၄ ခု၊ ၁၂ ခု။",
    "expected": "MISMATCH",
    "actual": false
  },
  {
    "id": "decimal",
    "dir": "zh-my",
    "source": "请送3.5瓶。",
    "target": "၃.၅ ဘူး ပို့ပါ။",
    "expected": "ABSTAIN",
    "actual": false
  },
  {
    "id": "range",
    "dir": "zh-my",
    "source": "请送3-5瓶。",
    "target": "၃-၅ ဘူး ပို့ပါ။",
    "expected": "ABSTAIN",
    "actual": false
  },
  {
    "id": "approx",
    "dir": "zh-my",
    "source": "大约三十六个。",
    "target": "၃၆ ခုလောက်။",
    "expected": "ABSTAIN",
    "actual": false
  },
  {
    "id": "identifier",
    "dir": "my-zh",
    "source": "A123",
    "target": "A123",
    "expected": "ABSTAIN",
    "actual": false
  },
  {
    "id": "no_number",
    "dir": "zh-my",
    "source": "请确认位置。",
    "target": "နေရာကို အတည်ပြုပါ။",
    "expected": "ABSTAIN",
    "actual": false
  },
  {
    "id": "ambiguous_scope",
    "dir": "my-zh",
    "source": "၂၄ ခု ၄၂ ခု မဟုတ်ပါ။",
    "target": "二十四个，不是四十二个。",
    "expected": "ABSTAIN",
    "actual": false
  },
  {
    "id": "changed_unit",
    "dir": "zh-my",
    "source": "请送三十六瓶。",
    "target": "၃၆ ခု ပို့ပါ။",
    "expected": "MISMATCH",
    "actual": false
  }
];
const rows=fixtures.map(compare); const metrics={}; for(const k of ['bag','ordered','role']) metrics[k]={correct:rows.filter(r=>r[k]===r.expected).length,total:rows.length,wrong:rows.filter(r=>r[k]!==r.expected).map(r=>r.id)}; console.log(JSON.stringify({scope:'LIMITED_AUTHORED_COUNT_ROLE_DIAGNOSTIC_NOT_TRANSLATION_GATE',rows,metrics},null,2));
