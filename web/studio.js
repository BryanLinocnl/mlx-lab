/* MLX Lab · Playground de modelos e exclusão de projetos.
   Usa os helpers globais do index: $, h, icon, call, NS, KEY, nf, df, pf, bytes, PROJECTS, machines, refresh. */
'use strict';

const PG={id:null,machine:null,info:null,error:'',conv:[],set:null,busy:null,files:[],canvas:[],cvSel:0,cvView:'code',rec:null};
const PG_DEFAULT={runtime:'transformers',system:'',temperature:0,repetition_penalty:1.2,top_k:5,seed:'',max_output_tokens:'',stop:[],structured:false,schema:'',code_execution:false,function_calling:false,functions:''};
const CAPS=[['text','Texto','i-text'],['image','Imagem','i-image'],['audio','Áudio','i-audio'],['code','Código','i-code'],['tools','Ferramentas','i-fn'],['system','Instruções do sistema','i-terminal']];
const FINISH={cancelled:'interrompida',stop:'fim natural',stop_sequence:'sequência de parada',max_tokens:'limite de tokens',tool_call:'chamada de função'};
const IGNORED={system:'as instruções do sistema',tools:'as ferramentas',attachments:'os anexos',history:'o histórico da conversa (responde só à última mensagem)'};
const EXT={html:'html',htm:'html',javascript:'js',js:'js',typescript:'ts',ts:'ts',jsx:'jsx',tsx:'tsx',python:'py',py:'py',css:'css',json:'json',bash:'sh',sh:'sh',shell:'sh',rust:'rs',rs:'rs',svg:'svg',sql:'sql',go:'go',java:'java',c:'c',cpp:'cpp',swift:'swift',markdown:'md',md:'md'};
const EXAMPLES={
  functions:[{name:'consultar_clima',description:'Retorna a previsão do tempo de uma cidade.',parameters:{type:'object',properties:{cidade:{type:'string',description:'Nome da cidade'},unidade:{type:'string',enum:['celsius','fahrenheit']}},required:['cidade']}}],
  schema:{type:'object',properties:{resposta:{type:'string'},confianca:{type:'number',minimum:0,maximum:1}},required:['resposta']}
};

const studio=$('studio');
const studioOpen=()=>!studio.hidden;
const caps=()=>PG.info?.capabilities||{};
const has=(list,v)=>Array.isArray(list)&&list.includes(v);
const keyOf=kind=>`mlx-pg-${kind}:${PG.machine}:${PG.id}`;
function readJSON(k){try{return JSON.parse(localStorage.getItem(k)||'null')}catch{return null}}
function svgUse(id,cls){const s=document.createElementNS(NS,'svg');s.setAttribute('class',cls);const u=document.createElementNS(NS,'use');u.setAttribute('href','#'+id);s.append(u);return s}
function iconBtn(id,label,fn,cls='icon-btn'){const b=h('button',cls);b.type='button';b.title=label;b.setAttribute('aria-label',label);b.append(icon(id));if(fn)b.onclick=fn;return b}
function flash(btn){const u=btn.querySelector('use'),old=u.getAttribute('href');u.setAttribute('href','#i-check');btn.classList.add('ok');setTimeout(()=>{u.setAttribute('href',old);btn.classList.remove('ok')},1200)}
async function copy(text,btn){try{await navigator.clipboard.writeText(text);if(btn)flash(btn)}catch{}}
function download(name,content,type='text/plain'){const a=document.createElement('a');a.href=content.startsWith?.('data:')?content:URL.createObjectURL(new Blob([content],{type}));a.download=name;document.body.append(a);a.click();a.remove()}
function save(){
  try{
    const slim=PG.conv.map(t=>t.files?{...t,files:t.files.map(f=>f.data&&f.data.length>300000?{...f,data:'',dropped:true}:f)}:t);
    localStorage.setItem(keyOf('conv'),JSON.stringify(slim.slice(-60)));
    localStorage.setItem(keyOf('set'),JSON.stringify(PG.set));
  }catch{}
}

/* ---------- rota ---------- */
function trainingStatus(p){return ['Treinando','Salvando'].includes(p?.status)}
function playgroundLocked(){const p=PROJECTS.find(p=>p.id===PG.id);return !!PG.info?.training||trainingStatus(p)}
function openPlayground(id){if(trainingStatus(PROJECTS.find(p=>p.id===id)))return;location.hash='#playground/'+encodeURIComponent(id)}
function closePlayground(){history.pushState('',document.title,location.pathname+location.search);route()}
function route(){
  const m=location.hash.match(/^#playground\/(.+)$/);
  if(!m){if(studioOpen()){PG.busy?.abort();studio.hidden=true;document.body.classList.remove('studio-open')}return}
  studio.hidden=false;document.body.classList.add('studio-open');
  const id=decodeURIComponent(m[1]);
  if(id!==PG.id||PG.machine!==$('machine').value||!PG.info)loadModel(id);else renderAll();
}
async function loadModel(id){
  PG.busy?.abort();
  Object.assign(PG,{id,machine:$('machine').value,info:null,busy:null,live:null,error:'',files:[],cvSel:0,cvAnchor:'',cvView:'code'});
  PG.set={...PG_DEFAULT,...(readJSON(keyOf('set'))||{})};
  const conv=readJSON(keyOf('conv'));PG.conv=Array.isArray(conv)?conv:[];
  studio.classList.remove('show-left','show-right');
  rebuildCanvas();renderAll();
  try{const info=await call('/api/'+PG.machine,{method:'POST',body:JSON.stringify({action:'model_info',id})});if(PG.id!==id)return;PG.info=info}
  catch(e){if(PG.id!==id)return;PG.error=e.message}
  renderAll();
}
window.pgOnList=()=>{
  if(!studioOpen())return;
  if(PG.machine&&PG.machine!==$('machine').value){closePlayground();return}
  renderList();
  const current=PROJECTS.find(p=>p.id===PG.id);
  if(current&&PG.info&&PG.info.training!==trainingStatus(current)){
    PG.info.training=trainingStatus(current);if(!PG.info.training){loadModel(PG.id);return}renderModelCard();renderComposer();
  }
};

/* ---------- desenho geral ---------- */
function renderAll(){renderTop();renderList();renderModelCard();renderSettings();renderThread();renderComposer();renderCanvas()}
function renderTop(){
  $('stName').textContent=PG.info?.name||PROJECTS.find(p=>p.id===PG.id)?.name||'Carregando…';
  const m=machines().find(x=>x.value===PG.machine);$('stExecName').textContent=m?m.name:'';$('stTelemetryMachine').textContent=m?.value==='local'?'Local':m?.name||'';$('stTelemetryMachine').title=m?.name||'';
  $('stExport').disabled=!PG.conv.length;$('stNew').disabled=!PG.conv.length||!!PG.busy;
}
function renderList(){
  const q=$('stSearch').value.trim().toLowerCase();
  const all=PROJECTS.filter(p=>p.id&&!p.missing);
  const list=all.filter(p=>!q||p.name.toLowerCase().includes(q));
  $('stCount').textContent=String(all.length);
  const box=$('stModels');
  if(!list.length){box.replaceChildren(h('p','st-empty-list',all.length?'Nenhum modelo com esse nome.':'Nenhum modelo neste executor.'));return}
  box.replaceChildren(...list.map(p=>{
    const b=h('button','st-model');b.type='button';b.dataset.s=KEY[p.status]||'ready';b.setAttribute('aria-current',String(p.id===PG.id));
    const t=h('span');t.append(h('b','',p.name),h('small','',(p.mode==='adapt'?'pós-treino':'do zero')+' · '+nf.format(p.step)+' passos'));
    b.disabled=trainingStatus(p);if(b.disabled)b.title='Pause ou encerre o treino para usar o Playground';
    b.append(h('i','dot'),t);b.onclick=()=>{studio.classList.remove('show-left');openPlayground(p.id)};return b;
  }));
}

/* ---------- cartão do modelo e configurações ---------- */
function capOn(c,key){
  if(key==='text')return has(c.input,'text')||has(c.output,'text');
  if(key==='image'||key==='audio')return has(c.input,key)||has(c.output,key);
  if(key==='code')return has(c.output,'code')||!!c.code_execution;
  return !!c[key];
}
function capChips(c){return CAPS.map(([k,label,ic])=>{const s=h('span','cap'+(capOn(c,k)?' on':''));s.append(icon(ic),document.createTextNode(label));s.title=capOn(c,k)?'Suportado':'Não suportado por este motor';return s})}
function renderModelCard(){
  const box=$('stModelCard'),i=PG.info,c=caps();
  if(!i){box.replaceChildren(h('p','mc-desc',PG.error||'Lendo o checkpoint…'));return}
  const head=h('div','mc-head'),ico=h('span','mc-ico');ico.append(icon('i-sparkles'));
  const t=h('div');t.append(h('b','',c.kind||'Modelo'),h('small','',i.engine));head.append(ico,t);
  const caps2=h('div','mc-caps');caps2.append(...capChips(c));
  const stats=h('dl','mc-stats');
  [['Parâmetros',i.params==null?'—':nf.format(i.params)],['Vocabulário',i.vocab==null?'—':nf.format(i.vocab)+(i.engine==='transformer-causal-v1'?' tokens':' palavras')],['Respostas',i.engine==='transformer-causal-v1'?'Texto livre':nf.format(i.answers)],['Melhor perda',i.best_loss==null?'—':df(i.best_loss,4)]]
    .forEach(([k,v])=>{const d=h('div');d.append(h('dt','',k),h('dd','',v));stats.append(d)});
  const line=h('dl','mc-line');
  [['Dataset',shortSource(i.dataset_label),i.dataset_label],i.mode==='adapt'?['Base',shortSource(i.base_label),i.base_label]:null,['Passo',nf.format(i.step)+(i.best_epoch?' · melhor época '+i.best_epoch:'')],i.reason?['Parada',i.reason]:null]
    .filter(Boolean).forEach(([k,v,t])=>{const d=h('div');const dd=h('dd','',v||'—');dd.title=t||v||'';d.append(h('dt','',k),dd);line.append(d)});
  box.replaceChildren(head,h('p','mc-desc',c.summary||''),caps2,stats,line);
  if(i.evaluation?.external?.total){const r=i.evaluation.external,n=h('div','st-notice');n.style.marginTop='12px';n.append(icon('i-info'),h('span','','Teste externo: '+r.correct+'/'+r.total+' rótulos exatos ('+pf.format(r.correct/r.total)+').'));box.append(n)}
  if(i.task==='intent'){const n=h('div','st-notice');n.style.marginTop='12px';n.append(icon('i-info'),h('span','','Dataset de intenções: os rótulos são categorias de atendimento, não ferramentas. Nenhuma função é executada.'));box.append(n)}
  if(playgroundLocked()){const n=h('div','st-notice');n.style.marginTop='12px';n.append(icon('i-info'),h('span','','Playground bloqueado durante o treino. Pause ou encerre para testar o modelo.'));box.append(n)}
}
function fnList(){try{const v=JSON.parse(PG.set.functions||'[]');return Array.isArray(v)?v.filter(f=>f&&typeof f.name==='string'):[]}catch{return[]}}
function setRange(id,v){const r=$(id);r.value=v;r.style.setProperty('--fill',((v-r.min)/(r.max-r.min)*100)+'%')}
function renderSettings(){
  const s=PG.set,c=caps(),known=!!PG.info,samp=c.sampling||[];
  $('runtimeHF').setAttribute('aria-pressed',String(s.runtime!=='llama.cpp'));
  $('runtimeGGUF').setAttribute('aria-pressed',String(s.runtime==='llama.cpp'));
  $('runtimeGGUF').disabled=!(PG.info?.llama_available&&PG.info?.engine==='transformer-causal-v1'&&PG.info?.task!=='intent');
  $('runtimeHint').textContent=PG.info?.llama_available?'Na primeira execução, converte o checkpoint para GGUF conforme a configuração do executor. A base original não é alterada.':'llama.cpp ainda não instalado neste executor.';
  $('stSystem').value=s.system;
  $('sysBadge').textContent=known&&!c.system?'ignorado':'';$('sysBadge').title=known&&!c.system?'Este motor não usa instruções do sistema':'';
  const toolsOk={structured:!!c.structured,code:!!c.code_execution,fn:!!c.tools};
  $('toolsBadge').textContent=known&&!toolsOk.structured&&!toolsOk.code&&!toolsOk.fn?'sem suporte':'';$('toolsBadge').title=$('toolsBadge').textContent?'Este motor não usa ferramentas':'';
  [['swStructured','structured',toolsOk.structured],['swCode','code_execution',toolsOk.code],['swFn','function_calling',toolsOk.fn]].forEach(([id,k,ok])=>{
    const b=$(id);b.setAttribute('aria-checked',String(!!s[k]&&ok));b.disabled=known&&!ok;b.title=known&&!ok?'Este motor não suporta':'';
  });
  const fns=fnList();
  $('fnInfo').textContent=(fns.length?fns.map(f=>f.name).join(', '):'Nenhuma função declarada')+(c.tools?' · '+(c.tool_protocol==='native'?'template nativo':'protocolo experimental'):'');
  $('schemaInfo').textContent=s.schema.trim()?'Esquema JSON definido':'Resposta em JSON por esquema';
  setRange('stTemp',s.temperature);$('stTempVal').value=s.temperature;
  setRange('stRep',s.repetition_penalty);$('stRepVal').value=s.repetition_penalty;
  setRange('stTopK',s.top_k);$('stTopKVal').value=s.top_k;
  $('stSeed').value=s.seed;$('stMax').value=s.max_output_tokens;
  for(const [row,k] of [['rowTemp','temperature'],['rowRep','repetition_penalty'],['rowTopK','top_k'],['rowSeed','seed'],['rowMax','max_output_tokens'],['rowStop','stop']])
    $(row).classList.toggle('off',known&&!samp.includes(k));
  $('stStops').replaceChildren(...s.stop.map((v,i)=>{const chip=h('span','stop-chip');chip.append(h('span','',JSON.stringify(v).slice(1,-1)),iconBtn('i-x','Remover '+v,()=>{s.stop.splice(i,1);save();renderSettings()}));return chip}));
  const n=toolsActive().length;$('stToolsCount').textContent=n;$('stToolsCount').hidden=!n;
}
function toolsActive(){
  const s=PG.set,c=caps(),out=[];
  if(s.function_calling&&c.tools)out.push(...fnList().map(f=>({type:'function',...f})));
  if(s.code_execution&&c.code_execution)out.push({type:'code_execution'});
  return out;
}
$('runtimeHF').onclick=()=>{PG.set.runtime='transformers';save();renderSettings()};
$('runtimeGGUF').onclick=()=>{PG.set.runtime='llama.cpp';save();renderSettings()};
const bindNum=(id,k,min,max,isInt)=>{
  const set=v=>{v=Number(String(v).replace(',','.'));if(!Number.isFinite(v))return;v=Math.min(max,Math.max(min,isInt?Math.round(v):v));PG.set[k]=v;save();renderSettings()};
  $(id).oninput=e=>{PG.set[k]=+e.target.value;setRange(id,+e.target.value);$(id+'Val').value=e.target.value;save()};
  $(id+'Val').onchange=e=>set(e.target.value);
};
bindNum('stTemp','temperature',0,2,false);
bindNum('stTopK','top_k',1,20,true);
bindNum('stRep','repetition_penalty',1,2,false);
$('stSystem').oninput=e=>{PG.set.system=e.target.value;save()};
$('stSeed').onchange=e=>{PG.set.seed=e.target.value.replace(/[^\d-]/g,'');save();renderSettings()};
$('stMax').onchange=e=>{PG.set.max_output_tokens=e.target.value.replace(/\D/g,'');save();renderSettings()};
$('stStopIn').onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();const v=e.target.value;if(v&&!PG.set.stop.includes(v)&&PG.set.stop.length<8){PG.set.stop.push(v);save();renderSettings()}e.target.value=''}};
[['swStructured','structured'],['swCode','code_execution'],['swFn','function_calling']].forEach(([id,k])=>$(id).onclick=()=>{
  PG.set[k]=!PG.set[k];
  if(k==='function_calling'&&PG.set[k]&&!fnList().length){save();renderSettings();return openToolEditor('functions')}
  if(k==='structured'&&PG.set[k]&&!PG.set.schema.trim()){save();renderSettings();return openToolEditor('schema')}
  save();renderSettings()});
$('stDefaults').onclick=()=>{PG.set={...PG_DEFAULT,system:PG.set.system,functions:PG.set.functions,schema:PG.set.schema};save();renderSettings()};
$('editFns').onclick=()=>openToolEditor('functions');
$('editSchema').onclick=()=>openToolEditor('schema');

/* ---------- editor de ferramentas / esquema ---------- */
let toolMode='functions';
function validateTool(){
  const raw=$('toolText').value.trim();$('toolNames').replaceChildren();
  if(!raw){$('toolError').textContent='';return {ok:true,value:''}}
  let v;try{v=JSON.parse(raw)}catch(e){$('toolError').textContent='JSON inválido: '+e.message;return {ok:false}}
  if(toolMode==='functions'){
    if(!Array.isArray(v))v=[v];
    const bad=v.findIndex(f=>!f||typeof f!=='object'||typeof f.name!=='string'||!/^[A-Za-z_][\w.-]{0,63}$/.test(f.name));
    if(bad>=0){$('toolError').textContent=`A função ${bad+1} precisa de um "name" válido (letras, números, _ . -).`;return {ok:false}}
    $('toolNames').append(...v.map(f=>{const c=h('span','chip');c.append(icon('i-fn'),document.createTextNode(f.name+'()'));return c}));
    $('toolError').textContent='';return {ok:true,value:JSON.stringify(v,null,2)};
  }
  if(typeof v!=='object'||Array.isArray(v)||!v){$('toolError').textContent='O esquema deve ser um objeto JSON.';return {ok:false}}
  $('toolError').textContent='';return {ok:true,value:JSON.stringify(v,null,2)};
}
function openToolEditor(kind){
  toolMode=kind;const fn=kind==='functions';
  $('toolEyebrow').textContent=fn?'Chamada de funções':'Saída estruturada';
  $('toolTitle').textContent=fn?'Declarações de funções':'Esquema da resposta';
  $('toolLead').textContent=fn?'Lista JSON de funções que o modelo pode chamar: nome, descrição e parâmetros (JSON Schema). As chamadas aparecem na conversa e você responde com o resultado.':'JSON Schema que a resposta do modelo deve seguir.';
  $('toolText').value=fn?PG.set.functions:PG.set.schema;validateTool();$('toolDlg').showModal();setTimeout(()=>$('toolText').focus(),30);
}
$('toolText').oninput=validateTool;
$('toolText').onkeydown=e=>{if(e.key==='Tab'){e.preventDefault();const t=e.target,a=t.selectionStart;t.setRangeText('  ',a,t.selectionEnd,'end')}};
$('toolExample').onclick=()=>{$('toolText').value=JSON.stringify(EXAMPLES[toolMode],null,2);validateTool()};
$('toolClose').onclick=$('toolCancel').onclick=()=>{$('toolDlg').close()};
$('toolDlg').addEventListener('close',()=>{if(toolMode==='functions'&&!fnList().length)PG.set.function_calling=false;if(toolMode==='schema'&&!PG.set.schema.trim())PG.set.structured=false;save();renderSettings()});
$('toolForm').onsubmit=e=>{
  e.preventDefault();const r=validateTool();if(!r.ok)return;
  if(toolMode==='functions'){PG.set.functions=r.value;if(r.value)PG.set.function_calling=true}else{PG.set.schema=r.value;if(r.value)PG.set.structured=true}
  save();$('toolDlg').close();
};

/* ---------- abas e painéis ---------- */
function tab(name){
  document.querySelectorAll('.st-tabs [role=tab]').forEach(b=>b.setAttribute('aria-selected',String(b.dataset.pane===name)));
  $('paneSettings').hidden=name!=='paneSettings';$('paneCanvas').hidden=name!=='paneCanvas';
}
document.querySelectorAll('.st-tabs [role=tab]').forEach(b=>b.onclick=()=>tab(b.dataset.pane));
const narrow=w=>matchMedia(`(max-width:${w}px)`).matches;
function showRight(pane){
  if(pane)tab(pane);
  if(narrow(860)){studio.classList.add('show-right');studio.classList.remove('show-left')}
  else studio.classList.remove('no-right');
  syncPanelButton();
}
function syncPanelButton(){$('stRightBtn').setAttribute('aria-pressed',String(narrow(860)?studio.classList.contains('show-right'):!studio.classList.contains('no-right')))}
$('stRightBtn').onclick=()=>{
  if(narrow(860)){studio.classList.toggle('show-right');studio.classList.remove('show-left')}
  else studio.classList.toggle('no-right');
  syncPanelButton();
};
$('stLeftBtn').onclick=()=>{studio.classList.toggle('show-left');studio.classList.remove('show-right');syncPanelButton()};
$('stScrim').onclick=()=>{studio.classList.remove('show-left','show-right');syncPanelButton()};
addEventListener('resize',syncPanelButton);
$('stToolsBtn').onclick=()=>{
  showRight('paneSettings');const g=$('grpTools');g.open=true;g.scrollIntoView({block:'nearest',behavior:'smooth'});
  g.classList.add('pulse');setTimeout(()=>g.classList.remove('pulse'),900);
};
$('stBack').onclick=closePlayground;
$('stSearch').oninput=renderList;
$('stNew').onclick=()=>{PG.conv=[];PG.canvas=[];save();renderAll();$('stInput').focus()};
$('stExport').onclick=()=>download(`playground-${(PG.info?.name||PG.id).replace(/[^\w-]+/g,'-')}.json`,JSON.stringify({modelo:PG.info,configuracao:PG.set,conversa:PG.conv},null,2),'application/json');
addEventListener('keydown',e=>{if(e.key==='Escape'&&studioOpen()&&!document.querySelector('dialog[open]')&&(studio.classList.contains('show-left')||studio.classList.contains('show-right'))){studio.classList.remove('show-left','show-right');syncPanelButton()}});

/* ---------- conversa ---------- */
function hello(){
  const box=h('div','st-hello'),i=PG.info,c=caps();
  const mark=document.createElementNS(NS,'svg');mark.setAttribute('class','mark');mark.setAttribute('viewBox','0 0 28 28');const u=document.createElementNS(NS,'use');u.setAttribute('href','#logo');mark.append(u);
  box.append(mark,h('p','eyebrow',i?c.kind||'Modelo':'Carregando'),h('h2','',i?i.name:PG.error?'Não deu para abrir o modelo':'Lendo o checkpoint…'));
  if(PG.error){const n=h('div','st-notice err');n.style.maxWidth='560px';n.style.margin='14px auto 0';n.append(icon('i-alert'),h('span','',PG.error));box.append(n);return box}
  if(!i)return box;
  box.append(h('p','',(c.summary||'')+(i.dataset_label?` Treinado com ${i.dataset_label.split('/').at(-1)}.`:'')));
  const chips=h('div','caps');chips.append(...capChips(c));box.append(chips);
  if(i.samples?.length){
    box.append(h('div','st-suggest-label','Perguntas do dataset para testar'));
    const g=h('div','st-suggest');
    g.append(...i.samples.slice(0,4).map(q=>{const b=h('button','sg');b.type='button';b.title=q;b.append(h('span','',q),icon('i-arrow-up'));b.onclick=()=>send(q);return b}));
    box.append(g);
  }
  return box;
}
// HTML in model output is text, not executable markup. Only the sandboxed
// Canvas preview runs HTML/JS, on explicit selection.
const markdownRenderer=window.markdownit({html:false,breaks:true,linkify:false});
markdownRenderer.disable('image');
// Shared fence parser: the same keys and text are used in streaming and final turns.
function markdownBlocks(text){
  const blocks=[];let last=0,n=0;const re=/```([\w+#.-]*)([^\n]*)\r?\n([\s\S]*?)(```|$)/g;let m;
  while((m=re.exec(text))){
    if(m.index>last)blocks.push({type:'prose',text:text.slice(last,m.index)});
    const ext=Object.values(EXT).join('|'),filename=new RegExp('([\\w./-]+\\.(?:'+ext+'))(?:[`*\\s:]*)$','i');
    const heading=text.slice(last,m.index).trim().split('\n').at(-1)||'';
    const name=(m[2].trim().match(filename)||m[1].match(filename)||heading.match(filename))?.[1];
    const lang=EXT[m[1].toLowerCase()]?m[1]:(name?.split('.').at(-1)||m[1]||'');
    blocks.push({type:'code',n:n++,lang,name,code:m[3].replace(/\r?\n$/,''),partial:!m[4]});
    last=re.lastIndex;
  }
  if(last<text.length)blocks.push({type:'prose',text:text.slice(last)});
  return blocks;
}
function prose(box,text,streaming){
  if(streaming)text=text.replace(/(?:```[^\n]*|`{1,2})$/,'');
  const template=document.createElement('template');
  template.innerHTML=markdownRenderer.render(text);
  for(const link of template.content.querySelectorAll('a')){link.target='_blank';link.rel='noopener noreferrer'}
  box.append(template.content);
}
function md(text,ti,pi=0,streaming=false){
  const box=h('div','md');
  for(const part of markdownBlocks(text)){
    if(part.type==='prose')prose(box,part.text,streaming);
    else box.append(codeCard(part,`${ti}:t${pi}:${part.n}`));
  }
  if(!box.childNodes.length&&!streaming)box.append(h('p','','(resposta vazia)'));
  return box;
}
function jsonView(v){
  const pre=h('pre','json');const s=typeof v==='string'?v:JSON.stringify(v,null,2)??String(v);
  const esc=s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  pre.innerHTML=esc.replace(/("(?:\\u[a-fA-F0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(?:true|false|null)\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/g,
    x=>`<span class="${/^"/.test(x)?(/:$/.test(x)?'k':'s'):/^(true|false|null)$/.test(x)?'b':'n'}">${x}</span>`);
  return pre;
}
function fileName(item,i){return item.name||`trecho-${i+1}.${EXT[(item.lang||'').toLowerCase()]||'txt'}`}
function codeCard(item,key,output){
  const card=h('div','code-card'),head=h('div','cc-head');
  const idx=PG.canvas.findIndex(c=>c.key===key);
  head.append(icon(output!==undefined?'i-terminal':'i-code'),h('b','',output!==undefined?'Execução de código · '+(item.lang||'python'):(item.name||item.lang||'código')),h('span','spacer'));
  const cp=iconBtn('i-copy','Copiar código');cp.onclick=()=>copy(item.code,cp);
  head.append(cp);
  if(idx>=0)head.append(iconBtn('i-panel-right','Abrir no canvas',()=>{PG.cvSel=idx;PG.cvAnchor='';PG.cvView=previewable(PG.canvas[idx])?'preview':'code';renderCanvas();showRight('paneCanvas')}));
  card.append(head,h('pre','cc-body',item.code));
  if(output!==undefined){const o=h('div','tc-section');o.append(h('div','tc-label','Saída'),h('pre','json',String(output||'(sem saída)')));card.append(o)}
  return card;
}
function mediaSrc(p,fallback){if(p.url)return p.url;if(!p.data)return '';return p.data.startsWith('data:')?p.data:`data:${p.mime||fallback};base64,${p.data}`}
function imageCard(p){
  const f=h('figure','img-card'),img=document.createElement('img'),src=mediaSrc(p,'image/png');
  img.src=src;img.alt=p.alt||'Imagem gerada pelo modelo';img.loading='lazy';img.onclick=()=>lightbox(src,p.alt||'Imagem gerada');
  const cap=h('figcaption');cap.append(h('span','',p.alt||'Imagem gerada'),iconBtn('i-expand','Ampliar',()=>lightbox(src,p.alt||'Imagem gerada')),iconBtn('i-download','Baixar imagem',()=>download(p.name||'imagem.'+((p.mime||'image/png').split('/')[1]||'png'),src)));
  f.append(img,cap);return f;
}
function lightbox(src,cap){$('lbImg').src=src;$('lbCap').textContent=cap;$('lbDown').onclick=()=>download('imagem.png',src);$('lightbox').showModal()}
$('lbClose').onclick=()=>$('lightbox').close();
$('lightbox').onclick=e=>{if(e.target===$('lightbox'))$('lightbox').close()};
const clock=s=>!Number.isFinite(s)?'0:00':Math.floor(s/60)+':'+String(Math.floor(s%60)).padStart(2,'0');
function audioCard(p){
  const wrap=h('div','a-wrap'),card=h('div','audio-card'),src=mediaSrc(p,'audio/wav'),a=new Audio(src);a.preload='metadata';
  const play=h('button','a-play');play.type='button';play.setAttribute('aria-label','Tocar');play.append(icon('i-play'));
  const main=h('div','a-main'),top=h('div','a-top'),time=h('span','','0:00');top.append(h('b','',p.title||'Áudio gerado'),time);
  const wave=h('div','a-wave');let seed=[...src.slice(-400)].reduce((s,ch)=>(s*31+ch.charCodeAt(0))>>>0,7);
  const bars=Array.from({length:56},(_,i)=>{seed=(seed*1103515245+12345)>>>0;const b=h('i');b.style.height=(18+((seed>>>16)%82)*Math.sin(Math.PI*(i+.5)/56)**.4)+'%';return b});
  wave.append(...bars);main.append(top,wave);
  const dl=iconBtn('i-download','Baixar áudio',()=>download(p.name||'audio.'+((p.mime||'audio/wav').split('/')[1]||'wav'),src));
  card.append(play,main,dl);wrap.append(card);
  if(p.transcript){const t=h('p','fig-sub',p.transcript);t.style.margin='0 4px';wrap.append(t)}
  const paint=()=>{const f=a.duration?a.currentTime/a.duration:0;bars.forEach((b,i)=>b.classList.toggle('on',i/bars.length<f));time.textContent=clock(a.currentTime)+' / '+clock(a.duration)};
  a.onloadedmetadata=paint;a.ontimeupdate=paint;
  a.onplay=a.onpause=a.onended=()=>{play.querySelector('use').setAttribute('href',a.paused?'#i-play':'#i-pause');play.setAttribute('aria-label',a.paused?'Tocar':'Pausar')};
  play.onclick=()=>a.paused?a.play().catch(()=>{}):a.pause();
  wave.onclick=e=>{const r=wave.getBoundingClientRect();if(a.duration){a.currentTime=(e.clientX-r.left)/r.width*a.duration;paint()}};
  return wrap;
}
function toolCard(p,turn){
  const done=p.response!==undefined,card=h('div','tool-card');card.dataset.state=done?'done':'pending';
  const head=h('div','tc-head'),ico=h('span','tc-ico');ico.append(icon('i-fn'));const t=h('div');t.style.minWidth='0';
  t.append(h('small','','Chamada de função'),h('b','',p.name+'()'));head.append(ico,t,h('span','tc-state',done?'Respondida':'Aguardando resposta'));
  const args=h('div','tc-section');args.append(h('div','tc-label','Argumentos'),jsonView(p.args??{}));
  const res=h('div','tc-section');res.append(h('div','tc-label','Resposta da função'));
  if(done)res.append(jsonView(p.response));
  else{
    const ta=h('textarea','code-input');ta.rows=3;ta.spellcheck=false;ta.placeholder='{"resultado": "..."}';ta.setAttribute('aria-label','Resposta de '+p.name);
    const foot=h('div','tc-foot'),b=h('button','btn primary sm');b.type='button';b.append(icon('i-arrow-up'),document.createTextNode('Enviar resposta'));
    b.disabled=!!PG.busy||turn!==PG.conv.at(-1);
    b.onclick=()=>{const raw=ta.value.trim();if(!raw)return ta.focus();let v=raw;try{v=JSON.parse(raw)}catch{}p.response=v;save();if(turn.parts.filter(x=>x.type==='tool_call').every(x=>x.response!==undefined))generate();else renderThread()};
    foot.append(b);res.append(ta,foot);
  }
  card.append(head,args,res);return card;
}
function renderPart(p,turn,ti,n){
  switch(p.type){
    case 'text':return md(p.text||'',ti,n);
    case 'code':return codeCard({lang:p.language||p.lang||'',code:p.code||'',name:p.name},`${ti}:p${n}`);
    case 'code_execution':return codeCard({lang:p.language||'python',code:p.code||''},`${ti}:p${n}`,p.output??'');
    case 'image':return imageCard(p);
    case 'audio':return audioCard(p);
    case 'tool_call':return toolCard(p,turn);
    default:{const c=h('div','code-card'),hd=h('div','cc-head');hd.append(icon('i-braces'),h('b','',p.type||'dados'));const b=h('div','tc-section');b.append(jsonView(p));c.append(hd,b);return c}
  }
}
const textOf=parts=>(parts||[]).filter(p=>p.type==='text').map(p=>p.text).join('\n');
function userTurn(t){
  const d=h('div','turn user');
  if(t.files?.length){const f=h('div','user-files');t.files.forEach(x=>{if(x.kind==='image'&&x.data){const img=document.createElement('img');img.src=x.data;img.alt=x.name;f.append(img)}else{const a=h('span','att');a.append(icon(x.kind==='audio'?'i-audio':'i-file'),h('span','',x.name));f.append(a)}});d.append(f)}
  if(t.text)d.append(h('div','bubble',t.text));return d;
}
function modelTurn(t,ti){
  const d=h('div','turn model'),av=document.createElementNS(NS,'svg');av.setAttribute('class','avatar');av.setAttribute('viewBox','0 0 28 28');const u=document.createElementNS(NS,'use');u.setAttribute('href','#logo');av.append(u);
  const body=h('div','turn-body'),meta=h('div','turn-meta');meta.append(h('b','',PG.info?.name||'Modelo'));
  const m=t.meta||{};
  if(m.latency_ms!=null)meta.append(h('span','tm',(m.latency_ms<10?df(m.latency_ms,2):nf.format(Math.round(m.latency_ms)))+' ms'));
  if(m.timings?.tokens_per_second!=null){const x=h('span','tm',df(m.timings.tokens_per_second,2)+' tok/s');x.title='Velocidade depois do primeiro token';meta.append(x)}
  if(m.timings?.ttft_ms!=null){const x=h('span','tm',df(m.timings.ttft_ms/1000,2)+' s TTFT');x.title='Tempo até o primeiro token';meta.append(x)}
  if(m.usage)meta.append(h('span','tm',nf.format(m.usage.input_tokens)+' → '+nf.format(m.usage.output_tokens)+(m.coverage?' palavras':' tokens')));
  if(m.finish)meta.append(h('span','tm',m.coverage&&m.finish==='stop'?'resposta selecionada':FINISH[m.finish]||m.finish));
  if(m.coverage)meta.append(h('span','tm',m.coverage[0]+'/'+m.coverage[1]+' palavras conhecidas'));
  if(m.step!=null)meta.append(h('span','tm','passo '+nf.format(m.step)));
  body.append(meta);
  if(t.error){const n=h('div','st-notice err');n.append(icon('i-alert'),h('span','',t.error));const r=h('button','btn sm');r.type='button';r.append(icon('i-refresh'),document.createTextNode('Tentar de novo'));r.onclick=regenerate;r.disabled=!!PG.busy;if(ti===PG.conv.length-1)n.append(r);body.append(n);d.append(av,body);return d}
  (t.parts||[]).forEach((p,n)=>body.append(renderPart(p,t,ti,n)));
  if(PG.info?.task==='intent'){const n=h('div','st-notice');n.append(icon('i-info'),h('span','','Classificação de intenção, não chamada de ferramenta.'));body.append(n)}
  if(t.ignored?.length){const n=h('div','st-notice');const items=t.ignored.map(k=>IGNORED[k]||k);n.append(icon('i-info'),h('span','','Este motor ignorou '+(items.length>1?items.slice(0,-1).join(', ')+' e '+items.at(-1):items[0])+'.'));body.append(n)}
  if(m.coverage&&m.coverage[1]&&!m.coverage[0]){const n=h('div','st-notice');n.append(icon('i-alert'),h('span','','Nenhuma palavra inteira foi reconhecida. O modelo pode usar fragmentos conhecidos, mas a resposta exige cautela.'));body.append(n)}
  if(t.alternatives?.length>1){
    const box=h('div','alts'),hd=h('div','alts-head');hd.append(h('span','','Distribuição das respostas'),h('span','','top '+t.alternatives.length));box.append(hd);
    t.alternatives.forEach(a=>{const r=h('div','alt');r.dataset.chosen=String(!!a.chosen);const tx=h('span','alt-text',a.text);tx.title=a.text;const bar=h('span','alt-bar'),b=h('b');b.style.width=Math.max(1,a.p*100)+'%';bar.append(b);r.append(tx,bar,h('span','alt-p',pf.format(a.p)));box.append(r)});
    body.append(box);
  }
  const acts=h('div','turn-actions'),cp=iconBtn('i-copy','Copiar resposta');cp.onclick=()=>copy(textOf(t.parts),cp);acts.append(cp);
  if(t.trace){acts.append(iconBtn('i-info','Inspetor de inferência',()=>openTrace(t)))}
  if(ti===PG.conv.length-1){const r=iconBtn('i-refresh','Gerar de novo',regenerate);r.disabled=!!PG.busy;acts.append(r)}
  body.append(acts);d.append(av,body);return d;
}
// Stick only when the reader is already at the end. Existing turns are not
// replaced on each poll, preserving scroll, selection and tool response inputs.
function updateThread(update){
  const box=$('stThread'),top=box.scrollTop,stick=box.scrollHeight-top-box.clientHeight<64;
  update(box);
  box.scrollTop=stick?box.scrollHeight:top;
}
function liveText(){
  // Older executors sent stage messages as text with zero tokens.
  return PG.live?.tokens ? PG.live.text||'' : '';
}
function liveTurn(){
  const d=h('div','turn model live-turn'),av=document.createElementNS(NS,'svg');av.setAttribute('class','avatar');av.setAttribute('viewBox','0 0 28 28');const u=document.createElementNS(NS,'use');u.setAttribute('href','#logo');av.append(u);
  const body=h('div','turn-body');body.append(h('div','turn-meta'),h('div','live-content'),h('div','typing'));
  d.append(av,body);return d;
}
function updateLive(d){
  const body=d.lastElementChild,txt=liveText(),live=PG.live||{};
  const phase=live.phase||(!live.tokens&&live.text)||'Gerando…';
  const elapsed=Math.max(0,Math.floor((Date.now()- (PG.startedAt||Date.now()))/1000));
  const label=live.tokens?'Gerando · '+nf.format(live.tokens)+' tokens':phase;
  const meta=body.querySelector('.turn-meta');meta.replaceChildren(h('b','',PG.info?.name||'Modelo'),h('span','tm',nf.format(elapsed)+' s'));
  if(live.tokens)meta.append(h('span','tm',nf.format(live.tokens)+' tokens'));
  if(live.timings?.tokens_per_second!=null)meta.append(h('span','tm',df(live.timings.tokens_per_second,2)+' tok/s'));
  if(live.timings?.ttft_ms!=null)meta.append(h('span','tm',df(live.timings.ttft_ms/1000,2)+' s TTFT'));
  if(live.step!=null)meta.append(h('span','tm','passo '+nf.format(live.step)));
  const ty=body.querySelector('.typing');ty.replaceChildren(h('i'),h('i'),h('i'),h('span','',label));
  if(d.dataset.text!==txt){body.querySelector('.live-content').replaceChildren(...(txt?[md(txt,PG.conv.length,0,true)]:[]));d.dataset.text=txt}
}
function renderThread(){
  updateThread(box=>{
    if(!PG.conv.length&&!PG.busy){box.replaceChildren(hello());return}
    box.replaceChildren(...PG.conv.map((t,i)=>t.role==='user'?userTurn(t):modelTurn(t,i)));
    if(PG.busy){const d=liveTurn();updateLive(d);box.append(d)}
  });
}
function renderLive(){
  const previous=PG.canvas.length;rebuildCanvas();
  updateThread(box=>{let d=box.querySelector('.live-turn');if(!d){d=liveTurn();box.append(d)}updateLive(d);
    if(PG.canvas.length>previous&&previous===0&&!narrow(860))showRight('paneCanvas');
  });
  renderCanvas();
}

/* ---------- canvas ---------- */
function rebuildCanvas(){
  const out=[],selected=PG.canvas[PG.cvSel]?.key;
  const turns=[...PG.conv];
  if(PG.busy&&liveText())turns.push({role:'assistant',parts:[{type:'text',text:liveText()}],streaming:true});
  turns.forEach((t,ti)=>{if(t.role!=='assistant'||!t.parts)return;
    t.parts.forEach((p,pi)=>{
      if(p.type==='text'){for(const b of markdownBlocks(p.text||''))if(b.type==='code')out.push({...b,turn:ti,key:`${ti}:t${pi}:${b.n}`,partial:!!t.streaming&&b.partial})}
      else if(p.type==='code'||p.type==='code_execution')out.push({turn:ti,key:`${ti}:p${pi}`,lang:p.language||p.lang||(p.type==='code_execution'?'python':''),code:p.code||'',name:p.name});
    })});
  out.forEach((c,i)=>c.file=fileName(c,i));
  PG.canvas=out;
  const idx=out.findIndex(c=>c.key===selected);
  PG.cvSel=idx>=0?idx:Math.min(PG.cvSel,Math.max(0,out.length-1));
}
const isWebRoot=c=>!!c&&(/^(html?|svg)$/i.test(c.lang)||/^\s*(<!doctype|<html|<svg)/i.test(c.code));
function previewRoot(c){
  if(!c||c.partial)return null;
  if(isWebRoot(c))return c;
  if(!/^(css|javascript|js)$/i.test(c.lang))return null;
  const roots=PG.canvas.filter(x=>x.turn===c.turn&&!x.partial&&isWebRoot(x));
  return roots.length===1?roots[0]:null;
}
const previewable=c=>!!previewRoot(c);
// A srcdoc document otherwise resolves relative links against the MLX Lab URL.
const CANVAS_ORIGIN='https://canvas.invalid';
function canvasURL(file){
  const path=String(file||'index.html').replace(/^\/+/, '');
  return new URL('/'+path,CANVAS_ORIGIN).href;
}
function previewDocument(root,anchor=''){
  const source=/^\s*<svg/i.test(root.code)?`<!doctype html><body style="margin:0;display:grid;place-items:center;min-height:100vh">${root.code}</body>`:root.code;
  const doc=new DOMParser().parseFromString(source,'text/html');
  // The virtual base is never used to fetch generated pages from the server.
  // Links are resolved against the current canvas and routed via the parent.
  doc.querySelectorAll('base').forEach(el=>el.remove());
  const base=doc.createElement('base');base.href=canvasURL(root.file);
  const bridge=doc.createElement('script');bridge.dataset.anchor=anchor;
  bridge.textContent=`(()=>{
    const initial=document.currentScript.dataset.anchor;
    function notice(text){
      let node=document.getElementById('mlx-preview-notice');
      if(!node){node=document.createElement('div');node.id='mlx-preview-notice';node.setAttribute('role','status');
        node.style.cssText='position:fixed;bottom:12px;left:12px;right:12px;z-index:2147483647;padding:10px 14px;border-radius:8px;background:#20242b;color:white;font:13px/1.4 system-ui;box-shadow:0 3px 12px #0004';document.body.append(node)}
      node.textContent=text;clearTimeout(node.timer);node.timer=setTimeout(()=>node.remove(),4000);
    }
    function scroll(hash){
      if(!hash||hash==='#'){window.scrollTo(0,0);return}
      let id;try{id=decodeURIComponent(hash.slice(1))}catch{id=hash.slice(1)}
      const target=document.getElementById(id)||document.getElementsByName(id)[0];
      if(target)target.scrollIntoView();else notice('Seção não encontrada nesta prévia: '+id);
    }
    document.addEventListener('click',event=>{
      const link=event.target.closest?.('a[href],area[href]');
      if(!link||event.defaultPrevented||link.hasAttribute('download'))return;
      const href=link.getAttribute('href');
      if(!href||href.startsWith('#')){event.preventDefault();scroll(href);return}
      event.preventDefault();
      parent.postMessage({type:'mlx-canvas-link',href},'*');
    });
    window.addEventListener('message',event=>{
      if(event.source!==parent||event.data?.type!=='mlx-canvas-reply')return;
      if(typeof event.data.notice==='string')notice(event.data.notice);
      else if(typeof event.data.anchor==='string')scroll(event.data.anchor);
    });
    if(initial)document.addEventListener('DOMContentLoaded',()=>scroll(initial),{once:true});
  })();`;
  doc.head.prepend(base,bridge);
  const peers=PG.canvas.filter(x=>x.turn===root.turn&&!x.partial&&x.key!==root.key);
  const local=(ref,ext)=>{
    // Never resolve URLs or pull files from other messages.
    if(!ref||/^(?:[a-z][a-z0-9+.-]*:|\/\/|#)/i.test(ref))return null;
    const path=ref.split(/[?#]/)[0].replace(/^\.\//,'').replace(/^\//,'');
    const files=peers.filter(x=>EXT[x.lang.toLowerCase()]===ext);
    const exact=files.filter(x=>x.name===path||x.file===path);
    if(exact.length===1)return exact[0];
    const base=files.filter(x=>(x.name||x.file).split('/').at(-1)===path.split('/').at(-1));
    if(base.length===1)return base[0];
    return files.length===1&&!files[0].name&&path.toLowerCase().endsWith('.'+ext)?files[0]:null;
  };
  const data=(mime,code)=>'data:'+mime+';charset=utf-8,'+encodeURIComponent(code.toWellFormed?.()??code);
  for(const el of doc.querySelectorAll('link[rel~="stylesheet"][href]')){
    const file=local(el.getAttribute('href'),'css');if(file)el.setAttribute('href',data('text/css',file.code));
  }
  for(const el of doc.querySelectorAll('script[src]')){
    const file=local(el.getAttribute('src'),'js');if(file)el.setAttribute('src',data('text/javascript',file.code));
  }
  return '<!doctype html>'+doc.documentElement.outerHTML;
}
// Only navigate between complete HTML pages belonging to the displayed response.
function routeCanvasLink(root,href){
  let url;
  try{url=new URL(href,canvasURL(root.file))}catch{return {notice:'Link inválido na prévia.'}}
  if(url.origin!==CANVAS_ORIGIN)return {notice:'Link externo não aberto na prévia.'};
  const pages=PG.canvas.filter(x=>x.turn===root.turn&&!x.partial&&isWebRoot(x)&&!/^\s*<svg/i.test(x.code));
  const path=url.pathname;
  const same=path===new URL(canvasURL(root.file)).pathname;
  if(same)return {page:root,anchor:url.hash};
  const candidates=pages.filter(x=>{
    const filePath=new URL(canvasURL(x.file)).pathname;
    return filePath===path||filePath===path.replace(/\/$/,'')+'.html'||filePath===path.replace(/\/?$/,'/')+'index.html';
  });
  if(candidates.length===1)return {page:candidates[0],anchor:url.hash};
  if(path==='/'||path==='/index.html'){
    const home=pages.find(x=>/^(?:\.\/)?index\.html?$/i.test(x.file))||pages[0];
    if(home)return {page:home,anchor:url.hash};
  }
  return {notice:'Página não gerada no Canvas: '+path};
}
window.addEventListener('message',event=>{
  const frame=$('cvBody').querySelector('.cv-frame');
  if(!frame||event.source!==frame.contentWindow||event.data?.type!=='mlx-canvas-link'||typeof event.data.href!=='string')return;
  const root=previewRoot(PG.canvas[PG.cvSel]);if(!root)return;
  const result=routeCanvasLink(root,event.data.href);
  if(result.notice){frame.contentWindow.postMessage({type:'mlx-canvas-reply',notice:result.notice},'*');return}
  if(result.page.key===root.key){
    frame.contentWindow.postMessage({type:'mlx-canvas-reply',anchor:result.anchor},'*');return;
  }
  PG.cvSel=PG.canvas.findIndex(x=>x.key===result.page.key);PG.cvAnchor=result.anchor;PG.cvView='preview';
  renderCanvas();
});
const cvPicker=$('cvPicker'),cvMenu=$('cvMenu');
function closeCvMenu(focus=false){cvPicker.setAttribute('aria-expanded','false');cvMenu.classList.remove('open');if(focus)cvPicker.focus()}
function selectCanvas(i){PG.cvSel=i;PG.cvAnchor='';PG.cvView=previewable(PG.canvas[i])?PG.cvView:'code';closeCvMenu(true);renderCanvas()}
cvPicker.onclick=()=>{const open=cvPicker.getAttribute('aria-expanded')==='true';if(open)closeCvMenu();else{cvPicker.setAttribute('aria-expanded','true');cvMenu.classList.add('open')}};
cvPicker.onkeydown=e=>{if(e.key==='ArrowDown'||e.key==='ArrowUp'){e.preventDefault();cvPicker.setAttribute('aria-expanded','true');cvMenu.classList.add('open');cvMenu.querySelector('[aria-selected="true"]')?.focus()}};
cvMenu.onkeydown=e=>{const items=[...cvMenu.querySelectorAll('[role=option]')],i=items.indexOf(document.activeElement);
  if(e.key==='Escape'){e.preventDefault();e.stopPropagation();closeCvMenu(true)}
  else if(['ArrowDown','ArrowUp','Home','End'].includes(e.key)){e.preventDefault();items[e.key==='Home'?0:e.key==='End'?items.length-1:(i+(e.key==='ArrowDown'?1:-1)+items.length)%items.length]?.focus()}
};
document.addEventListener('pointerdown',e=>{if(!$('cvFiles').contains(e.target))closeCvMenu()});
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&cvPicker.getAttribute('aria-expanded')==='true')closeCvMenu(true)});
let cvListSig='',cvBodyState=null;
function renderCanvas(){
  const list=PG.canvas,c=list[PG.cvSel];
  $('cvCount').textContent=list.length;$('cvCount').hidden=!list.length;
  cvPicker.disabled=!list.length;$('cvPickerLabel').textContent=c?.file||'Sem arquivos';cvPicker.title=c?.file||'Sem arquivos';
  if(!list.length)closeCvMenu();
  const sig=JSON.stringify(list.map((x,i)=>[x.key,x.file,x.partial,i===PG.cvSel]));
  if(sig!==cvListSig){cvListSig=sig;
    const focused=cvMenu.contains(document.activeElement)?document.activeElement.dataset.key:null;
    cvMenu.replaceChildren(h('div','menu-head','Arquivos do canvas'),...list.map((x,i)=>{
      const b=h('button','opt');b.type='button';b.dataset.key=x.key;b.setAttribute('role','option');b.setAttribute('aria-selected',String(i===PG.cvSel));b.title=x.file;
      const label=h('span');label.append(h('b','',x.file),h('small','',x.partial?'Recebendo código…':x.lang||'Texto'));b.append(icon('i-code'),label,svgUse('i-check','icon check'));b.onclick=()=>selectCanvas(i);return b
    }));
    if(focused)[...cvMenu.querySelectorAll('[role=option]')].find(b=>b.dataset.key===focused)?.focus();
  }
  const can=previewable(c);if(!can)PG.cvView='code';
  $('cvCode').setAttribute('aria-pressed',String(PG.cvView==='code'));$('cvPrev').setAttribute('aria-pressed',String(PG.cvView==='preview'));$('cvPrev').disabled=!can;
  $('cvCopy').disabled=$('cvDown').disabled=$('cvCode').disabled=!c;
  const body=$('cvBody'),root=previewRoot(c),preview=PG.cvView==='preview'&&root?previewDocument(root,PG.cvAnchor||''):null,state=JSON.stringify([c?.key,c?.file,c?.code,PG.cvView,preview]);
  if(state===cvBodyState)return;
  cvBodyState=state;
  if(!c){const e=h('div','cv-empty');e.append(icon('i-code'),h('b','','O código aparece aqui'),h('span','','Quando o modelo responder com código, cada trecho vira um arquivo no canvas, com prévia para HTML e SVG.'));body.replaceChildren(e);return}
  if(PG.cvView==='preview'){
    const f=document.createElement('iframe');f.className='cv-frame';f.title='Prévia de '+c.file;f.setAttribute('sandbox','allow-scripts');
    f.srcdoc=preview;body.replaceChildren(f);return;
  }
  const top=body.scrollTop,left=body.scrollLeft,same=body.dataset.key===c.key;
  const lines=c.code.split('\n').length,g=h('div','cv-code');g.append(h('pre','cv-lines',Array.from({length:lines},(_,i)=>i+1).join('\n')),h('pre','cv-src',c.code));body.replaceChildren(g);
  body.dataset.key=c.key;if(same){body.scrollTop=top;body.scrollLeft=left}
}
$('cvCode').onclick=()=>{PG.cvView='code';renderCanvas()};
$('cvPrev').onclick=()=>{PG.cvView='preview';renderCanvas()};
$('cvCopy').onclick=()=>{const c=PG.canvas[PG.cvSel];if(c)copy(c.code,$('cvCopy'))};
$('cvDown').onclick=()=>{const c=PG.canvas[PG.cvSel];if(c)download(c.file,c.code)};

/* ---------- composer ---------- */
function renderComposer(){
  const c=caps(),inputs=c.input||['text'],media=inputs.filter(x=>x!=='text');
  const locked=playgroundLocked();
  const run=$('stRun');run.classList.toggle('stop',!!PG.busy);run.disabled=(!PG.info||PG.info.ready===false||locked)&&!PG.busy;
  run.querySelector('use').setAttribute('href',PG.busy?'#i-stop':'#i-arrow-up');run.querySelector('span').textContent=PG.busy?'Parar':'Executar';
  const at=$('stAttachBtn');at.disabled=locked||!media.length;at.title=media.length?'Anexar '+media.map(x=>({image:'imagem',audio:'áudio',file:'arquivo',video:'vídeo'}[x]||x)).join(', '):'Este motor aceita só texto';at.setAttribute('aria-label',at.title);
  $('stFile').accept=media.map(x=>x==='image'?'image/*':x==='audio'?'audio/*':x==='video'?'video/*':'*/*').join(',');
  $('stMic').hidden=!inputs.includes('audio');$('stMic').disabled=locked;$('stMic').setAttribute('aria-pressed',String(!!PG.rec));
  $('stInput').disabled=locked||PG.info?.ready===false;
  $('stInput').placeholder=locked?'Pause ou encerre o treino para conversar.':PG.info?.ready===false?'Aguarde o primeiro checkpoint do treino do zero.':PG.info?`Mensagem para ${PG.info.name}…`:'Escreva um prompt…';
  renderAttach();renderTop();
}
function renderAttach(){
  const box=$('stAttach');box.hidden=!PG.files.length;
  box.replaceChildren(...PG.files.map((f,i)=>{const a=h('span','att');if(f.kind==='image'){const img=document.createElement('img');img.src=f.data;img.alt='';a.append(img)}else a.append(icon(f.kind==='audio'?'i-audio':'i-file'));a.append(h('span','',f.name),iconBtn('i-x','Remover anexo',()=>{PG.files.splice(i,1);renderAttach()}));return a}));
}
function addFile(file){
  if(file.size>4e6){alertTurn('Anexos de até 4 MB.');return}
  const r=new FileReader();r.onload=()=>{PG.files.push({name:file.name,type:file.type,kind:file.type.startsWith('image/')?'image':file.type.startsWith('audio/')?'audio':file.type.startsWith('video/')?'video':'file',data:r.result});renderAttach()};r.readAsDataURL(file);
}
function alertTurn(msg){PG.conv.push({role:'assistant',error:msg});renderThread()}
$('stAttachBtn').onclick=()=>$('stFile').click();
$('stFile').onchange=e=>{[...e.target.files].forEach(addFile);e.target.value=''};
$('stMic').onclick=async()=>{
  if(PG.rec){PG.rec.stop();return}
  try{
    const stream=await navigator.mediaDevices.getUserMedia({audio:true}),rec=new MediaRecorder(stream),chunks=[];
    rec.ondataavailable=e=>chunks.push(e.data);
    rec.onstop=()=>{stream.getTracks().forEach(t=>t.stop());PG.rec=null;addFile(new File(chunks,'gravacao.webm',{type:rec.mimeType||'audio/webm'}));renderComposer()};
    PG.rec=rec;rec.start();renderComposer();
  }catch(e){alertTurn('Microfone indisponível: '+e.message)}
};
const input=$('stInput');
function autosize(){input.style.height='auto';input.style.height=Math.min(220,input.scrollHeight)+'px'}
input.oninput=autosize;
input.onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();$('stComposer').requestSubmit()}};
$('stComposer').onsubmit=e=>{e.preventDefault();if(PG.busy){PG.busy.abort();return}send()};
input.addEventListener('paste',e=>{const files=[...e.clipboardData.files];if(files.length&&!$('stAttachBtn').disabled){e.preventDefault();files.forEach(addFile)}});

function send(text){
  text=(text??input.value).trim();if((!text&&!PG.files.length)||PG.busy||!PG.info||PG.info.ready===false||playgroundLocked())return;
  PG.conv.push({role:'user',text,files:PG.files.length?PG.files:undefined});PG.files=[];input.value='';autosize();
  generate();
}
function regenerate(){
  if(PG.busy||playgroundLocked())return;
  while(PG.conv.length&&PG.conv.at(-1).role==='assistant'&&!PG.conv.at(-1).parts?.some(p=>p.type==='tool_call'&&p.response!==undefined))PG.conv.pop();
  if(PG.conv.length)generate();else renderAll();
}
function messages(){
  const out=[];
  for(const t of PG.conv){
    if(t.role==='user'){
      const files=(t.files||[]).filter(f=>f.data);
      out.push({role:'user',content:files.length?[{type:'text',text:t.text||''},...files.map(f=>({type:f.kind,mime:f.type,name:f.name,data:f.data}))]:t.text||''});
    }else if(t.parts){
      const calls=t.parts.filter(p=>p.type==='tool_call');
      out.push({role:'assistant',content:textOf(t.parts),...(calls.length?{tool_calls:calls.map(p=>({id:p.id,name:p.name,args:p.args}))}:{})});
      calls.filter(p=>p.response!==undefined).forEach(p=>out.push({role:'tool',tool_call_id:p.id,name:p.name,content:typeof p.response==='string'?p.response:JSON.stringify(p.response)}));
    }
  }
  return out;
}
async function generate(){
  if(playgroundLocked()||!PG.info)return;
  const id=PG.id,machine=PG.machine,ctrl=new AbortController(),s=PG.set;PG.busy=ctrl;PG.live=null;PG.startedAt=Date.now();
  rebuildCanvas();renderThread();renderComposer();save();
  let schema;if(s.structured&&caps().structured){try{schema=JSON.parse(s.schema)}catch{}}
  const body={action:'generate_start',runtime:s.runtime,id,messages:messages(),system:s.system,tools:toolsActive(),
    settings:{temperature:s.temperature,repetition_penalty:s.repetition_penalty,top_k:s.top_k,seed:s.seed,max_output_tokens:s.max_output_tokens,stop:s.stop,...(schema?{response_schema:schema}:{})}};
  try{
    const send=data=>call('/api/'+machine,{method:'POST',body:JSON.stringify(data)});
    const {job}=await send(body);
    let stopped=false;
    let r;
    while(true){
      if(ctrl.signal.aborted&&!stopped){stopped=true;await send({action:'generate_cancel',id,job})}
      const status=await send({action:'generate_status',id,job});
      if(status.status==='error')throw Error(status.error);
      if(status.status==='done'){r=status.result;break}
      if(PG.id===id&&PG.machine===machine){PG.live=status;renderLive()}
      await new Promise(resolve=>setTimeout(resolve,400));
    }
    if(PG.id!==id||PG.machine!==machine)return;
    PG.conv.push({role:'assistant',parts:r.parts||[],alternatives:r.alternatives,ignored:r.ignored,trace:r.trace,
      request:{messages:body.messages,system:body.system,tools:body.tools,settings:body.settings,runtime:body.runtime},
      meta:{latency_ms:r.latency_ms,usage:r.usage,finish:r.finish,coverage:r.coverage,step:r.step,timings:r.timings}});
  }catch(e){if(PG.id!==id||PG.machine!==machine)return;PG.conv.push({role:'assistant',error:e.message})}
  finally{if(PG.busy===ctrl){PG.busy=null;PG.live=null}}
  if(PG.id!==id||PG.machine!==machine)return;
  rebuildCanvas();save();renderThread();renderComposer();renderCanvas();
  if(!narrow(860)&&document.activeElement===document.body)input.focus({preventScroll:true});
}

let inspected=null;
function openTrace(t){
  inspected={trace:t.trace,metrics:t.meta,request:t.request,response:t.parts};
  const x=t.trace,m=t.meta||{},tim=m.timings||{};
  const rows=[['Motor',x.runtime],['Checkpoint',x.checkpoint],['Passo',m.step??'—'],['Arquitetura',x.architecture||'—'],['Tokens de saída',m.usage?.output_tokens??'—'],['Precisão',x.gguf_format||x.dtype||'—'],['Velocidade',tim.tokens_per_second==null?'—':df(tim.tokens_per_second,2)+' tok/s'],['Primeiro token',tim.ttft_ms==null?'—':df(tim.ttft_ms/1000,2)+' s']];
  $('traceSummary').replaceChildren(...rows.map(([k,v])=>{const d=h('div');d.append(h('div','fig-label',k),h('b','',String(v)));return d}));
  $('traceInfo').textContent=JSON.stringify(inspected,null,2);
  $('traceDlg').showModal();
}
$('traceClose').onclick=()=>$('traceDlg').close();
$('traceCopy').onclick=()=>navigator.clipboard.writeText(JSON.stringify(inspected,null,2));
$('traceExport').onclick=()=>download('inferencia.json',JSON.stringify(inspected,null,2),'application/json');

/* ---------- excluir modelo ---------- */
let delTarget=null;
function openDelete(p){
  delTarget=p;const remote=$('machine').value!=='local';
  $('delTitle').textContent=p.name;$('delFiles').checked=false;$('delFilesRow').hidden=!!p.missing;
  $('delPath').textContent=p.path+(p.size?' · '+bytes(p.size):'');
  $('delKeep').textContent=p.missing?'A pasta não foi encontrada; o modelo só sai do painel.':remote?'Sem marcar, a pasta continua no servidor e pode ser apagada depois.':'Sem marcar, a pasta continua no disco e pode ser apagada depois pelo Finder.';
  $('delError').textContent='';delSync();$('delDlg').showModal();
}
function delSync(){const f=$('delFiles').checked;$('delNote').hidden=!f;$('delKeep').hidden=f;$('delGoText').textContent=f?'Excluir modelo e arquivos':'Remover do painel'}
$('delFiles').onchange=delSync;
$('delClose').onclick=$('delCancel').onclick=()=>$('delDlg').close();
$('delForm').onsubmit=async e=>{
  e.preventDefault();const b=$('delGo'),p=delTarget;if(!p)return;b.disabled=true;$('delGoText').textContent='Excluindo…';$('delError').textContent='';
  try{
    await api({action:'delete',id:p.id,files:$('delFiles').checked});
    for(const k of ['conv','set'])localStorage.removeItem(`mlx-pg-${k}:${$('machine').value}:${p.id}`);
    $('delDlg').close();lastView='';await refresh();
    if(studioOpen()&&PG.id===p.id)closePlayground();
  }catch(err){$('delError').textContent=err.message;delSync()}
  finally{b.disabled=false}
};

addEventListener('hashchange',route);
route();
