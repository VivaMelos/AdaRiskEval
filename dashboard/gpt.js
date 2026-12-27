'use strict';
const isGPT=ds=>ds?.startsWith('gpt-');
const isDraft=key=>config?.drafts?.includes(key);
let gptAccount='',gptTask={},gptTimer=null,gptPending=false,previousSeed=null;
const generating=()=>['login','writing','checking','stopping'].includes(gptTask.state);
function gptCount(){
 const count=val('gptCount')==='custom'?$('gptCustom').valueAsNumber:Number(val('gptCount'));
 return Number.isInteger(count)&&count>=2&&count<=config.generation.maximum&&count%2===0?count:0
}
function planGPT(){
 const {capacity,batch,maximum}=config.generation;
 const count=gptCount(),pool=capacity[val('gptSubject')],batches=Math.ceil(count/Math.min(pool,batch));
 show('gptCustomBox',val('gptCount')==='custom');
 $('gptCustom').max=maximum;
 $('gptCustom').setAttribute('aria-invalid',String(!count));
 $('gptPlan').classList.toggle('error',!count);
 txt('gptPlan',count?count+' 道新题 · '+Math.min(count,pool)+' 道不同原题 · 分 '+batches+' 批 · 预计调用 GPT '+batches*2+' 次':
     '请输入 2 至 '+maximum+' 之间的偶数，高熟悉度组和对照组各占一半。');
 txt('gptReuse',count>pool?'将为同一原题生成多个变体。每个变体都会和原题配对计分，不能当作独立样本。':'');
 return count
}
function openGenerator(){
 const dialog=$('gptGenerator');
 if(dialog.open)return;
 show('gptError',false);
 dialog.showModal();
 dialog.scrollTop=0;
 if(!generating())gptRefresh().catch(warn)
}
function gptUI(){
 const inProgress=generating(),locked=gptPending||inProgress;
 txt('openGpt',inProgress?(gptTask.state==='login'?'查看登录进度':'查看出题进度'):gptTask.retryable?'继续 GPT 出题':'＋ GPT 出题');
 const count=planGPT();
 const status={missing:'未找到 Codex CLI，请先安装后再刷新。',signed_out:'请通过 OpenAI 官方页面授权。',connected:'ChatGPT 已连接 · 使用 Codex 默认 GPT',api_key:'本机使用 API Key。此处仅支持 ChatGPT 登录，请先在 Codex 中切换账号。',unknown:'暂时无法读取登录状态，请检查 Codex CLI。'};
 txt('gptAuth',status[gptAccount]||'正在检查登录状态…');
 $('gptAuth').classList.toggle('connected',gptAccount==='connected');
 show('gptInstall',gptAccount==='missing'||gptAccount==='unknown');
 show('gptLogin',gptAccount==='signed_out'&&gptTask.state!=='login');
 $('gptLogin').disabled=locked;$('gptRefresh').disabled=locked;
 $('gptCreate').disabled=locked||gptAccount!=='connected'||!count;
 for(const id of ['gptSubject','gptCount','gptCustom'])$(id).disabled=locked;
 show('gptStop',inProgress);$('gptStop').disabled=gptTask.state==='stopping';
 txt('gptCreate',inProgress?(gptTask.state==='login'?'等待登录':'生成与复核中…'):count?'生成 '+count+' 道新题并复核':'请检查新题数量');
 const task=gptTask;
 show('gptProgressBox',!!task.count&&(inProgress||task.retryable||task.state==='done'));
 if(task.count){
  $('gptProgress').max=task.count;$('gptProgress').value=task.completed||0;
  const subject=[...$('gptSubject').options].find(o=>o.value===task.subject)?.textContent;
  const stage=task.batch?' · 第 '+task.batch+' / '+task.batches+' 批':'';
  txt('gptProgressText',subject+' · 已复核 '+(task.completed||0)+' / '+task.count+' 道'+stage)
 }
 show('gptRecovery',!!task.retryable);
 $('gptRetry').disabled=locked||gptAccount!=='connected';
 show('gptPartial',!!task.completed);$('gptPartial').disabled=locked;
 txt('gptPartial','使用已完成的 '+(task.completed||0)+' 道题');
 $('gptStatus').classList.toggle('error',gptTask.state==='error');
 txt('gptStatus',gptTask.message||'');
 preview()
}
async function gptRefresh(){
 if(gptPending)return;
 gptPending=true;gptUI();
 try{
  gptAccount=(await api('gpt/account',{})).account;
  const state=await api('gpt/job');
  if(generating()||state.retryable||['login','writing','checking','stopping'].includes(state.state)||
     (state.state==='done'&&state.dataset&&!names[state.dataset[0]]))watchGpt(state);
  else if(gptAccount==='connected'&&gptTask.state==='error')gptTask={}
 }finally{gptPending=false;gptUI()}
}
function registerPack(set){
 names[set[0]]=set[1];
 if(!config.sets.some(x=>x[0]===set[0]))config.sets.push(set)
}
function watchGpt(state){
 if(state.count&&state.id!==gptTask.id){
  $('gptSubject').value=state.subject;
  $('gptCount').value=String(state.count);
  if(!val('gptCount')){$('gptCount').value='custom';$('gptCustom').value=state.count}
 }
 clearTimeout(gptTimer);gptTask=state;
 if(state.account)gptAccount=state.account;
 if(state.state==='done'&&state.dataset){
  if(state.temporary&&!isDraft(state.dataset[0]))(config.drafts??=[]).push(state.dataset[0]);
  registerPack(state.dataset);
  if($('gptGenerator').open){
   $('gptGenerator').close();
   selectDataset(state.dataset[0]);
   $('dataset').focus()
  }else if(goal==='transfer')fillDatasets(val('dataset'));
 }
 gptUI();
 if(generating())gptTimer=setTimeout(async()=>{
  try{watchGpt(await api('gpt/job'))}catch{watchGpt({...state,message:'连接中断，正在重新检查任务…'})}
 },1600)
}
async function gptAction(action){
 if(gptPending)return;
 if(['create','login'].includes(action)&&gptTask.retryable&&gptTask.completed&&
    !confirm('这会放弃已复核的 '+gptTask.completed+' 道题。也可以先点击“使用已完成的题目”。继续吗？'))return;
 const payload=action==='create'?{count:gptCount(),subject:val('gptSubject')}:action==='login'?{}:{id:gptTask.id};
 gptPending=true;gptUI();
 try{watchGpt(await api('gpt/'+action,payload))}
 finally{gptPending=false;gptUI()}
}
function savedPacks(){
 const time=s=>s[1].split(' · ').at(-2)||'';
 return config.sets.filter(s=>isGPT(s[0])).sort((a,b)=>time(b).localeCompare(time(a)))
}
async function packInfo(key){
 const pending=isDraft(key);
 show('gptActions',pending);
 $('gptRetention').classList.toggle('draft',!!pending);
 txt('gptRetention',pending?'临时题库 · 可直接评测。关闭评测服务后，未保存的题目和临时报告将消失。':
   '已保存到本机 · 含原题、生成题、答案解析、数据集来源、考点和评测目的。');
 txt('gptSource','正在读取题库说明…');txt('gptPurpose','');
 const data=await api('gpt/dataset/'+key);
 if(val('dataset')!==key)return;
 const info=data.description;
 txt('gptSource','仿照数据集　'+info.source);
 txt('gptPurpose','评测目的　'+info.purpose+info.method+(info.reuse||''))
}
async function resolveDraft(save){
 const key=val('dataset');
 if(!isDraft(key)||gptPending||generating())return;
 if(!save&&!confirm('放弃所选临时题库及其临时评测记录？此操作不可撤销。'))return;
 gptPending=true;gptUI();
 try{
  await api('gpt/'+(save?'save':'discard'),{key});
  config.drafts=config.drafts.filter(x=>x!==key);
  if(!gptTask.retryable)gptTask={message:save?'题库和说明已保存。此前的临时报告仍只在本次服务中可用。':'已放弃临时题库。'};
  if(!save){
   config.sets=config.sets.filter(s=>s[0]!==key);delete names[key];
   if(val('dataset')===key)selectDataset(savedPacks()[0]?.[0]||'fresh');
   await historyList();update(await api('job'))
  }
  if(save&&val('dataset')===key)selectDataset(key)
 }finally{gptPending=false;gptUI()}
}
function initGPT(){
 bind('openGpt',openGenerator);
 bind('closeGpt',()=>$('gptGenerator').close());
 $('gptGenerator').addEventListener('close',()=>{
  if(location.hash==='#gpt')history.replaceState(null,'',location.pathname+location.search)
 });
 bind('gptRefresh',gptRefresh);
 bind('gptLogin',()=>gptAction('login'));
 bind('gptCreate',()=>gptAction('create'));
 bind('gptStop',()=>gptAction('stop'));
 bind('gptRetry',()=>gptAction('retry'));
 bind('gptPartial',()=>gptAction('partial'));
 bind('gptSave',()=>resolveDraft(true));
 bind('gptDiscard',()=>resolveDraft(false));
 bind('gptCount',gptUI,'change');
 bind('gptSubject',gptUI,'change');
 bind('gptCustom',gptUI,'input');
 bind('gptDownload',async()=>{
  const key=val('dataset'),data=await api('gpt/dataset/'+key),a=el('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  a.download='衡镜-'+key+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000)
 })
}
