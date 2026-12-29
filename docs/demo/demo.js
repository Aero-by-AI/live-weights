/* live-weights demo · Josué Iñaki Pico (Aero-by-AI) · AGPL-3.0
   Runs the panel with no server: /api/* is answered from data recorded on Qwen4-35B-A3B, and the weight editor really edits,
   in the memory of this browser, a few whole tensors of the model file. No model runs here and nothing is sent anywhere. */
(()=>{
window.ROTA='/'+location.pathname.split('/').pop().replace(/\.html$/,'').replace(/^index$/,'');
if(parent!==window&&parent.__demo){const f=parent.__demo;window.fetch=(u,o)=>f(u,o);return}
const real=window.fetch.bind(window),memo={},INFO={"modelo":"Qwen4-35B-A3B-Q8_0 (recorded sample)","total":882,"gb":0.007,"tensores":{"blk.0.hc_attn_norm.weight":["F32",[8192],"t.blk.0.hc_attn_norm.weight.bin"],"blk.12.ssm_conv1d.weight":["F32",[4,8192],"t.blk.12.ssm_conv1d.weight.bin"],"blk.18.ffn_down_shexp.weight":["Q8_0",[512,2048],"t.blk.18.ffn_down_shexp.weight.bin"],"blk.24.hc_ffn_norm.weight":["F32",[8192],"t.blk.24.hc_ffn_norm.weight.bin"],"blk.11.indexer.k_proj.weight":["BF16",[2048,128],"t.blk.11.indexer.k_proj.weight.bin"],"blk.18.ffn_up_shexp.weight":["Q8_0",[2048,512],"t.blk.18.ffn_up_shexp.weight.bin"],"blk.0.ssm_beta_alpha.weight":["BF16",[2048,64],"t.blk.0.ssm_beta_alpha.weight.bin"],"blk.1.ple_norm_query.weight":["F32",[8192],"t.blk.1.ple_norm_query.weight.bin"],"blk.11.attn_k.weight":["Q8_0",[2048,512],"t.blk.11.attn_k.weight.bin"],"blk.25.ssm_dt.bias":["F32",[32],"t.blk.25.ssm_dt.bias.bin"],"blk.25.ssm_norm.weight":["F32",[128],"t.blk.25.ssm_norm.weight.bin"],"blk.38.ffn_gate_inp.weight":["F32",[2048,256],"t.blk.38.ffn_gate_inp.weight.bin"],"blk.38.ffn_down_shexp.weight":["Q8_0",[512,2048],"t.blk.38.ffn_down_shexp.weight.bin"],"output_hc_norm.weight":["F32",[8192],"t.output_hc_norm.weight.bin"],"blk.11.attn_k_norm.weight":["F32",[256],"t.blk.11.attn_k_norm.weight.bin"],"blk.11.attn_q_norm.weight":["F32",[256],"t.blk.11.attn_q_norm.weight.bin"],"blk.25.ssm_a":["F32",[32],"t.blk.25.ssm_a.bin"]},"pacotes":{"moe_scanner_ficha":"camada","token_experts_especialista":1,"layer_twins_par":1,"weight_shapes_ver":"t","coord_tokens_palavra":1,"model_inspection_escrevem":1,"model_inspection_especialistas":1,"model_inspection_lista":1,"model_inspection_medidas":1},"lidas":["agent_sandbox_estado","answer_edit_estado","attention_heads_estado","attention_heads_ler","circuit_maker_contas","circuit_maker_estado","circuit_maker_receitas","conceitos","coord_tokens_estado","coord_tokens_palavra","creativity_estado","damage_map_estado","debugger_estado","diff_repair_estado","direcoes","edicoes","edicoes_guardadas","edit_bisect_estado","edit_dose_estado","edit_pair_estado","edit_timeline_estado","effect_test_estado","estado","expert_pruning_estado","family_effect_estado","fix_answer_estado","grader_placar","layer_restore_estado","layer_tracks_estado","layer_translator_estado","layer_twins_estado","layer_twins_par","model_inspection_escrevem","model_inspection_especialistas","model_inspection_estado","model_inspection_lista","model_inspection_medidas","model_inspection_parte","model_manual_estado","moe_scanner_estado","moe_scanner_estranhos","moe_scanner_ficha","moe_scanner_mapa","outlier_scan_estado","part_cards_estado","part_cards_fichas","partial_load_estado","persistent_edits_estado","ple_reader_estado","ple_reader_ler","presets_estado","processos","pulse_estado","pulse_mapa","retention_map_estado","sandbox_estado","state_map_estado","steering_estado","subject_map_estado","tensor_map_estado","tensor_names_estado","tensores","token_experts_especialista","token_experts_estado","trace_breakpoint_estado","trace_comparado","trace_decidido","trace_modelos","trace_uso","validation_estado","weight_shapes_conceitos","weight_shapes_cores","weight_shapes_estado","weight_shapes_mapa","weight_shapes_medidas","weight_shapes_tipos","weight_shapes_ver","word_set_estado"]},
SEM='Demo: no model is running here, so this part does not work. Everything shown was recorded on Qwen4-35B-A3B. To run it on your own model: github.com/Aero-by-AI/live-weights',
FORA='Not in the recorded sample of this demo.';
class Nao extends Error{}
const nao=m=>{throw new Nao(m)};
async function bruto(a){let r;for(let k=0;;k++)try{r=await real('data/'+a);break}catch(e){if(k==3)throw e;await new Promise(f=>setTimeout(f,400*(k+1)))}if(!r.ok)nao(FORA);return new Uint8Array(await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer())}
const pega=a=>memo[a]=memo[a]||bruto(a).then(b=>JSON.parse(new TextDecoder().decode(b))).catch(e=>{delete memo[a];throw e});
const IGN={tem:1,marca:1,vistos:1};
const chave=(r,q)=>r+'?'+Object.keys(q).filter(k=>!IGN[k]&&q[k]!=null&&q[k]!=='').sort().map(k=>k+'='+q[k]).join('&');

// ---------- the weight editor: the same conversions as live_weights.py, over the bytes of the GGUF ----------
const f32=new Float32Array(1),u32=new Uint32Array(f32.buffer),ED={},HIST=[];let BUSCA={};
function de16(h){const s=h&0x8000?-1:1,e=h>>10&31,m=h&1023;return s*(e?e==31?(m?NaN:Infinity):2**(e-15)*(1+m/1024):2**-14*(m/1024))}
const par=x=>{const r=Math.round(x);return Math.abs(x%1)===.5&&r%2?r-1:r};                      // half to even, as numpy
function para16(x){const s=x<0?0x8000:0;x=Math.abs(x);if(!x)return s;if(x>=65520)return s|0x7c00;if(x<2**-14)return s|par(x*2**24);let e=Math.floor(Math.log2(x));if(2**e>x)e--;let m=par((x/2**e-1)*1024);if(m==1024){m=0;e++}return s|e+15<<10|m}
function le(t,b){const n=b.length,dv=new DataView(b.buffer,b.byteOffset,n);let x;
 if(t=='F32'){x=new Float32Array(n/4);for(let i=0;i<x.length;i++)x[i]=dv.getFloat32(i*4,true)}
 else if(t=='BF16'){x=new Float32Array(n/2);const u=new Uint32Array(x.buffer);for(let i=0;i<x.length;i++)u[i]=dv.getUint16(i*2,true)<<16>>>0}
 else{x=new Float32Array(n/34*32);for(let k=0,j=0;k<n;k+=34){const d=de16(dv.getUint16(k,true));for(let i=0;i<32;i++)x[j++]=d*dv.getInt8(k+2+i)}}
 return x}
async function abre(nome){if(!INFO.tensores[nome])nao('The demo carries '+Object.keys(INFO.tensores).length+' whole tensors of this model. Pick one from the list.');
 if(!ED[nome]){const [tipo,dims,arq]=INFO.tensores[nome];ED[nome]=(async()=>{const x=le(tipo,await bruto(arq)),d=[...dims,1,1].slice(0,3);return{nome,tipo,d,n:x.length,disco:x,vivo:x.slice(),notas:[]}})().catch(e=>{delete ED[nome];throw e})}
 return ED[nome]}
// writes the wanted numbers with the rounding of the type: Q8_0 rewrites only the blocks of 32 where some number changed
function grava(t,ini,novo){let m=0;const v=t.vivo,n=novo.length;
 if(t.tipo=='Q8_0'){for(let b=0;b<n;b+=32){let mud=false,mx=0;for(let i=b;i<b+32;i++){const y=Math.fround(novo[i]);if(y!==v[ini+i])mud=true;mx=Math.max(mx,Math.abs(y))}
   if(!mud)continue;const d=mx/127,inv=d>0?1/d:0,h=de16(para16(d));
   for(let i=b;i<b+32;i++){const y=Math.fround(h*Math.max(-127,Math.min(127,par(novo[i]*inv))));if(y!==v[ini+i]){v[ini+i]=y;m++}}}}
 else for(let i=0;i<n;i++){let y=Math.fround(novo[i]);if(y===v[ini+i])continue;
   if(t.tipo=='BF16'){f32[0]=y;const u=u32[0];u32[0]=((u+0x7fff+(u>>>16&1))/65536>>>0)<<16>>>0;y=f32[0]}
   if(y!==v[ini+i]){v[ini+i]=y;m++}}
 return m}
const hora=()=>{const d=new Date,z=x=>String(x).padStart(2,'0');return`${z(d.getDate())}/${z(d.getMonth()+1)} ${z(d.getHours())}:${z(d.getMinutes())}:${z(d.getSeconds())}`};
function anota(t,antes,desc){t.notas.push(hora()+' '+desc);HIST.push({desc:t.nome.replace(/\.weight$/,'')+': '+desc,hora:hora().slice(6),t,antes})}
const norma=x=>{let s=0;for(const v of x)s+=v*v;return Math.sqrt(s)};
const faz=(op,v)=>op=='escala'?x=>x*v:op=='fixar'?()=>v:op=='somar'?x=>x+v:op=='ruido'?x=>x+v*Math.sqrt(-2*Math.log(1-Math.random()))*Math.cos(2*Math.PI*Math.random()):nao('unknown operation');
function regiao(t,q){const[w,h,p]=t.d,i=(k,p)=>q[k]==null||q[k]===''?p:+q[k],c0=Math.max(0,i('c0',0)),c1=Math.min(w,i('c1',w)),l0=Math.max(0,i('l0',0)),l1=Math.min(h,i('l1',h)),b=+q.bloco||0;if(!(c0<c1&&l0<l1&&b>=0&&b<p))nao('empty region or block out of range');return{c0,c1,l0,l1,b,base:w*h*b}}
function linha(t,q){const[w,h,p]=t.d,l=+q.linha||0,b=+q.bloco||0;if(b<0||b>=p)nao(`block ranges from 0 to ${p-1}`);if(l<0||l>=h)nao(`row ranges from 0 to ${h-1}`);return w*(l+h*b)}
const EDITOR={
 async estado(){const e=[];for(const n in ED){const t=await ED[n];if(t.notas.length)e.push({nome:n,notas:t.notas})}
  return{pid:'demo',motor:'demo',porta:0,so_leitura:false,repack:false,carga:'demo',saiu:null,modelo:INFO.modelo,tensores:INFO.total,achados:Object.keys(INFO.tensores).length,gb:INFO.gb,editados:e,historico:HIST.slice(-15).map(h=>({desc:h.desc,hora:h.hora,desfaz:true,mb:Math.round(h.antes.length*4/2**20*10)/10}))}},
 async ler(q){const t=await abre(q.t),w=t.d[0],ini=linha(t,q),x=t.vivo.subarray(ini,ini+w),col=Math.max(0,Math.min(+q.col||0,w-1)),n=Math.min(+q.n||128,w-col);let a=Infinity,b=-Infinity,s=0;for(const v of x){a=Math.min(a,v);b=Math.max(b,v);s+=v}
  return{nome:t.nome,tipo:t.tipo,dims:t.d,endereco:'browser memory',editavel:true,linha:+q.linha||0,bloco:+q.bloco||0,col,largura:w,valores:[...x.subarray(col,col+n)],disco:[...t.disco.subarray(ini+col,ini+col+n)],min:a,max:b,media:s/w,norma:norma(x)}},
 async por(q){const t=await abre(q.t),ini=linha(t,q),c=+q.coluna,antes=t.vivo[ini+c];if(!(c>=0&&c<t.d[0]))nao('column out of range');const guarda=t.vivo.slice(),novo=t.vivo.slice(ini,ini+t.d[0]);novo[c]=+q.valor;const m=grava(t,ini,novo),depois=t.vivo[ini+c];if(m)anota(t,guarda,`cell [${c},${+q.linha||0},${+q.bloco||0}] ${+antes.toPrecision(6)} -> ${+depois.toPrecision(6)}`);return{antes,depois,mudados:m}},
 async op(q){const t0=performance.now(),t=await abre(q.t),v=+q.v||0,f=faz(q.op,Math.fround(v)),guarda=t.vivo.slice(),[w,h]=t.d,novo=t.vivo.slice(),sel=[];let onde;const alc=q.alcance||'linha';
  if(alc=='achados'){if(BUSCA.t!=q.t)nao('No search has been run on this tensor.');for(const i of BUSCA.idx)sel.push(i);onde=BUSCA.idx.length+' search hits'}
  else if(alc=='regiao'){const r=regiao(t,q);for(let l=r.l0;l<r.l1;l++)for(let c=r.c0;c<r.c1;c++)sel.push(r.base+l*w+c);onde=`region rows ${r.l0}-${r.l1-1} columns ${r.c0}-${r.c1-1} block ${r.b}`}
  else if(alc=='linha'){const i=linha(t,q);for(let c=0;c<w;c++)sel.push(i+c);onde=`row ${+q.linha||0} block ${+q.bloco||0}`}
  else if(alc=='bloco'){const b=linha(t,{bloco:q.bloco});for(let i=0;i<w*h;i++)sel.push(b+i);onde='block '+(+q.bloco||0)}
  else if(alc=='tensor'){for(let i=0;i<t.n;i++)sel.push(i);onde='whole tensor'}else nao('unknown scope');
  let ped=0;for(const i of sel){novo[i]=f(novo[i]);ped+=(novo[i]-guarda[i])**2}
  const m=grava(t,0,novo);let quant=null;
  if(t.tipo=='Q8_0'){let re=0,so=0,vi=0,vf=0;const dentro=new Uint8Array(t.n);for(const i of sel){dentro[i]=1;const d=t.vivo[i]-guarda[i];re+=d*d;so+=(d-(novo[i]-guarda[i]))**2}
   let bl=0;for(let b=0;b<t.n;b+=32){let x=0;for(let i=b;i<b+32;i++){const d=t.vivo[i]-guarda[i];if(d){x=1;if(!dentro[i]){vi++;vf+=d*d}}}bl+=x}
   quant={tipo:t.tipo,bloco:32,realizado:Math.sqrt(re),vizinhos:vi,vizinhos_forca:Math.sqrt(vf),blocos:bl};if(q.op!='ruido')Object.assign(quant,{pedido:Math.sqrt(ped),sobra:Math.sqrt(so)})}
  if(m)anota(t,guarda,`${q.op} ${v} in ${onde}`);return{mudados:m,seg:Math.round((performance.now()-t0)/10)/100,quant}},
 async buscar(q){const t0=performance.now(),t=await abre(q.t),a=+q.a||0,b=+q.b||0,x=t.vivo,k=t.disco,F={igual:i=>Math.abs(x[i]-a)<=Math.max(Math.abs(a)*2e-3,1e-7),maior:i=>x[i]>a,menor:i=>x[i]<a,entre:i=>x[i]>=a&&x[i]<=b,abs_maior:i=>Math.abs(x[i])>a,abs_menor:i=>Math.abs(x[i])<a,mudou:i=>x[i]!==k[i],nao_mudou:i=>x[i]===k[i]}[q.cond]||nao('unknown condition');
  const idx=[];if(q.nova===false){if(BUSCA.t!=q.t)nao('Next search only works on the same tensor as the first one.');for(const i of BUSCA.idx)if(F(i))idx.push(i)}else for(let i=0;i<t.n;i++)if(F(i))idx.push(i);
  BUSCA={t:q.t,idx};const[w,h]=t.d;return{total:idx.length,guardados:idx.length,mostra:idx.slice(0,200).map(i=>({linha:Math.floor(i/w)%h,bloco:Math.floor(i/w/h),coluna:i%w,valor:x[i],i})),seg:Math.round((performance.now()-t0)/10)/100}},
 async imagem(q){const t=await abre(q.t),r=regiao(t,q),w=t.d[0],lw=r.c1-r.c0,lh=r.l1-r.l0,W=Math.min(+q.w||640,lw),H=Math.min(+q.h||320,lh),dif=q.modo=='diff',frc=q.modo=='forca',o=new Float32Array(W*H);let topo=0;
  for(let y=0;y<H;y++){const a=r.l0+Math.floor(y*lh/H),b=r.l0+Math.floor((y+1)*lh/H);for(let z=0;z<W;z++){const c=r.c0+Math.floor(z*lw/W),d=r.c0+Math.floor((z+1)*lw/W);let m=0,s=0,n=0;
   for(let l=a;l<b;l++)for(let k=c,i=r.base+l*w+c;k<d;k++,i++){const v=dif?t.vivo[i]-t.disco[i]:t.vivo[i];if(frc){s+=v*v;n++}else if(Math.abs(v)>Math.abs(m))m=v}
   const v=frc?Math.sqrt(s/n):m;o[y*W+z]=v;topo=Math.max(topo,Math.abs(v))}}
  const ord=o.map(Math.abs).sort(),esc=ord[Math.floor((ord.length-1)*.995)]||topo||1;let s='';for(const v of o)s+=String.fromCharCode(Math.round(Math.max(-1,Math.min(1,v/esc))*127)&255);
  return{nome:t.nome,tipo:t.tipo,dims:t.d,bloco:r.b,c0:r.c0,c1:r.c1,l0:r.l0,l1:r.l1,w:W,h:H,escala:topo||1,modo:dif?'diff':frc?'forca':'valor',amostra:false,dados:btoa(s)}},
 async desfazer(){const h=HIST.pop();if(!h)nao('Nothing to undo.');h.t.vivo.set(h.antes);h.t.notas.pop();return{desfeito:h.desc,tensores:1}},
 async restaurar(q){let n=0;for(const k in ED)if(q.t=='tudo'||q.t==k){const t=await ED[k];if(t.notas.length){t.vivo.set(t.disco);t.notas=[];n++}}for(let i=HIST.length;i--;)if(q.t=='tudo'||HIST[i].t.nome==q.t)HIST.splice(i,1);return{restaurados:n}},
 async restauro_verificar(){const p={conferidos:0,iguais:0,mb:0,desde:'the demo opened',diferentes:[],nao_lidos:[]};let ed=[];for(const k in ED){const t=await ED[k];p.conferidos++;p.mb+=t.n*4/2**20;let d=0;for(let i=0;i<t.n;i++)if(t.vivo[i]!==t.disco[i])d++;if(d)p.diferentes.push({tensor:k,bytes:d*(t.tipo=='F32'?4:t.tipo=='BF16'?2:1)});else p.iguais++;if(t.notas.length)ed.push(k)}
  p.mb=Math.round(p.mb*10)/10;p.veredito=p.diferentes.length?'falhou':p.conferidos?'ok':'sem evidencia';return{quando:hora(),pesos:p,saida:{veredito:'sem evidencia',motivo:'motor',erro:'the demo has no model running'},estado:ed.length?{veredito:'falhou',motivo:'sobras',sobras:{editados:ed},fixas:[]}:{veredito:'ok',motivo:'',fixas:[]}}}};
const RESPOSTAS={sandbox_estado:async(q)=>{const j=await grava0('sandbox_estado',q);return+q.de>0?{...j,falas:[]}:j},trace_estado:async()=>({corrida:0,pergunta:'',modelo:null,rodando:false,erro:'',n:0,ev:[]}),pulse_abrir:async()=>({ok:true}),persistent_edits_agora:async()=>nao(SEM),
 word_set_estado:async()=>(await pega('base.bin'))['word_set_estado?lado='+LADO],
 word_set_medir:async q=>{const B=await pega('base.bin'),p=x=>[...new Set(String(x).split(/[\s,;]+/).filter(Boolean))].join(' ');if(p(q.palavras)!=B['word_set_estado?'].res.pedido.join(' '))nao('The demo recorded only the list of feelings that comes written in the box. Other words need live-weights.');LADO=q.lado||'saida';return{ok:true}},
 // every word of every expert is in the sample, so the search by word is done here, over all of them
 token_experts_palavra:async q=>{const w=String(q.palavra||'').trim();if(!w)nao('Write a word.');if(!INV){INV=new Map;for(const d of Object.values(await pega('token_experts_especialista.bin')))for(const b of d.write||[])for(const l of b.lados)for(const[p,z]of l){let m=INV.get(p);if(!m)INV.set(p,m=new Map);const k=d.camada*256+d.esp;if(!(m.get(k)>=z))m.set(k,z)}}
  const formas=[' '+w,w].filter(p=>INV.has(p)),m=new Map;for(const p of formas)for(const[k,z]of INV.get(p))if(!(m.get(k)>=z))m.set(k,z);if(!m.size)nao('No expert of Qwen4 is linked to “'+w+'” above chance.');
  const it=[...m].sort((a,b)=>b[1]-a[1]).map(([k,z])=>({camada:k>>8,esp:k&255,forca:z,acaso:6.4,por:['write']})),c={};for(const i of it)c[i.camada]=(c[i.camada]||0)+1;
  return{palavra:w,formas,perto:[],write:{total:it.length,itens:it,camadas:Object.entries(c).map(([a,n])=>[+a,n])},read:null,total:it.length}},
 circuit_maker_conta:async q=>{const c=(await pega('base.bin'))['circuit_maker_contas?'].find(x=>x[0]==(q.receita||{}).name);return c?c[1]:nao('The demo has the calculation only for the ready recipes.')}};let LADO='saida',INV=null;
const CURTO={layer_tracks_estado:'so',edit_timeline_estado:'so',coord_tokens_estado:'lados',retention_map_estado:'res',layer_twins_estado:'res',part_cards_estado:'modelo',model_manual_estado:'manual',circuit_maker_estado:'rodada'};
async function grava0(r,q){const B=await pega('base.bin'),k=chave(r,q);
 const T=q.tem||q.marca,C=CURTO[r];if(T&&C&&B[k]&&B[k].marca===T){if(C=='so')return{marca:T,agora:B[k].agora};const c={...B[k]};if(C=='lados')delete c.lados;else c[C]=null;return c}
 if(k in B)return B[k];
 if(r.endsWith('_estado')&&B[r+'?']){const b=B[r+'?'];if([q.modelo,q.id,q.perfil,q.aberta].every(v=>!v||[b.modelo,b.id,b.perfil,b.atual,(b.modelo||{}).nome].includes(v)))return grava0(r,{tem:T})}
 const g=INFO.pacotes[r];
 if(g){let p=r;if(g!=1){const v=/^blk\.(\d+)\./.exec(q[g]||''),n=v?v[1]:/^\d+$/.test(q[g])?q[g]:'x';p+='.'+n}const P=await pega(p+'.bin');if(k in P)return P[k];nao(FORA)}
 nao(INFO.lidas.includes(r)?FORA:SEM)}
const demo=window.__demo=async(u,o)=>{const s=String(u),i=s.indexOf('/api/');if(i<0)return real(u,o);
 let[r,p]=s.slice(i+5).split('?');const q=Object.fromEntries(new URLSearchParams(p||''));if(o&&o.body)try{Object.assign(q,JSON.parse(o.body))}catch(e){}
 let j,k=200;try{j=await(Object.hasOwn(EDITOR,r)?EDITOR[r](q):Object.hasOwn(RESPOSTAS,r)?RESPOSTAS[r](q):grava0(r,q))}catch(e){if(!(e instanceof Nao))console.warn(r,e);k=400;j={erro:e instanceof Nao?e.message:'demo: '+e.message}}
 if(j&&typeof j.__erro=='string'){k=400;j={erro:j.__erro}}
 return new Response(JSON.stringify(j),{status:k,headers:{'Content-Type':'application/json'}})};
window.fetch=demo;
})();
