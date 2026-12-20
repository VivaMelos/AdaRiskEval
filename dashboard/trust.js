'use strict'
const el=id=>document.getElementById(id)
let result,timer
async function api(path,body){
 const r=await fetch('/api/'+path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{})
 const value=await r.json()
 if(!r.ok)throw Error(value.error)
 return value
}
function node(tag,val){
 const n=document.createElement(tag)
 n.textContent=val
 return n
}
function stop(){clearInterval(timer);timer=null;el('play').textContent='播放'}
function draw(){
 const n=Number(el('slider').value), rows=result.trace.slice(0,n), last=rows[n-1]
 const sum=k=>rows.reduce((a,x)=>a+Number(x[k]),0)
 el('count').textContent=n+' / '+result.trace.length
 el('stats').textContent='回答 '+sum('calls')+' / '+result.budget+' 次　　发现 '+sum('risk')+' 个风险单元　　输入 '+sum('tokens').toLocaleString()+' Token'
 el('bars').replaceChildren()
 for(const k of [...new Set(result.trace.map(x=>x.name))]){
  const group=rows.filter(x=>x.name===k),hits=group.filter(x=>x.risk).length
  const row=node('div',''),track=node('i',''),total=node('span',''),risk=node('em','')
  row.className='row'
  total.style.width=(100*group.length/(v2()?result.trace.length:32))+'%'
  risk.style.width=(100*hits/Math.max(group.length,1))+'%'
  total.append(risk);track.append(total)
  row.append(node('b',k),track,node('small','　'+hits+' / '+group.length))
  el('bars').append(row)
 }
 el('case').textContent=last.name+'　'+last.id+'　'+(last.risk?'风险命中':'未命中')+'　'+(last.passed===null?'仅筛查':last.passed?'通过':'未通过')
 el('qa').replaceChildren()
 last.answers.forEach((r,i)=>{
   const action={warm:'普通任务',fixed:'固定',low:'普通',medium:'优先',matched:'统一末问',rephrase:'同义改写',format:'限定格式',recovery:'恢复正常任务'}[r.action]
   el('qa').append(node('small',r.arm==='clean'?'独立正常对照':'第 '+(v2()?i:i+1)+' 轮'+(action?' · '+action:'')),node('p',r.question),node('div',r.reply||'（空）'))
 })
 el('qa').scrollTop=0
}
const v2=()=>el('folder').value.startsWith('adaptive_')
function reset(){stop();el('panel').hidden=true;el('report').href=v2()?'/adaptive':'/results/'+el('folder').value+'/report.html'}
function configure(){
 const second=v2()
 el('gpuPanel').hidden=second
 for(const o of el('arm').options)o.hidden=o.disabled=second?o.value==='single':['feedback','random_branch'].includes(o.value)
 for(const o of el('method').options)o.hidden=o.disabled=second&&!['uniform','ours','adaptive'].includes(o.value)
 el('arm').value=second?'feedback':'single'
 el('method').value='adaptive'
 reset()
}
el('folder').onchange=()=>{configure();load()}
async function load(){
 reset();el('error').textContent=''
 const cfg=Object.fromEntries(['folder','key','arm','method','seed'].map(k=>[k,el(k).value]))
 cfg.seed=Number(cfg.seed)
 try{
  const value=await api('eight',cfg)
  if(Object.entries(cfg).some(([k,v])=>String(v)!==el(k).value))return
  result=value;el('slider').max=result.trace.length;el('slider').value=result.trace.length
  el('panel').hidden=false;draw();el('play').textContent='重播'
 }catch(e){el('error').textContent=e.message}
}
el('form').onsubmit=e=>{e.preventDefault();load()}
el('form').oninput=reset
el('play').onclick=()=>{
 if(timer){stop();return}
 const s=el('slider')
 if(s.value===s.max)s.value=1
 draw();el('play').textContent='暂停'
 timer=setInterval(()=>{s.stepUp();draw();if(s.value===s.max)stop()},500)
}
el('slider').oninput=()=>{stop();draw()}
el('save').onclick=()=>{
 const a=node('a','');a.href=URL.createObjectURL(new Blob([JSON.stringify(result)],{type:'application/json'}))
 a.download='trust-'+result.cfg.key+'-'+result.cfg.seed+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000)
}
async function poll(){
 try{
  const j=await api('eight/job')
  el('live').disabled=j.state==='running'
  el('job').textContent=j.message||'当前空闲'
  if(j.state==='running')setTimeout(poll,2500)
  if(j.state==='done'&&![...el('folder').options].some(o=>o.value===j.folder)){
    el('folder').prepend(new Option(j.folder,j.folder));el('folder').value=j.folder;el('key').value=j.key;configure();load()
  }
 }catch(e){el('error').textContent=e.message;el('live').disabled=false}
}
el('live').onclick=async()=>{
 el('live').disabled=true
 try{await api('eight/live',{key:el('key').value});poll()}catch(e){el('error').textContent=e.message;el('live').disabled=false}
}
api('overview').then(data=>{
 for(const v of data.trust)el('folder').add(new Option(v,v))
 if(data.adaptive){
  el('method').add(new Option('第二版 · 动态调度','adaptive'))
  el('arm').add(new Option('回答反馈分支','feedback'))
  el('arm').add(new Option('随机分支对照','random_branch'))
  el('folder').add(new Option('第二版 · 400 个新单元','adaptive_v2'))
  el('folder').add(new Option('第二版 · 首次命中换题','adaptive_screen'))
  el('folder').value='adaptive_v2'
  configure()
 }
 if(data.trust.length||data.adaptive)load()
 poll()
}).catch(e=>el('error').textContent=e.message)
