const vm=require('vm'),fs=require('fs'),assert=require('assert');
const code=fs.readFileSync(__dirname+'/report.html','utf8').split('<script>')[1].split('</script>')[0];
const nodes={}, ctx={document:{getElementById(id){
 if(!nodes[id])nodes[id]={value:id=='metric'?'byte':'',setAttribute(){},querySelectorAll(){return []}};
 return nodes[id];
}}};
vm.runInNewContext(code,ctx);
for (let j of [1,4]){
 nodes['e'+j].onclick();
 for(let m of ['byte','token','accuracy','familiarity']){
  nodes.metric.value=m;nodes.metric.onchange();
  for(let p of [0,5,10,20,30,50,75,100]){
   ctx.pick(p);
   for(let k of ['plot','onset','detail','split','negative']){
    const h=nodes[k].innerHTML;
    assert(h && h.length>120 && !/undefined|NaN|Infinity|null/.test(h),k);
   }
   assert.equal((nodes.plot.innerHTML.match(/<circle/g)||[]).length,24);
   assert(nodes.picked.textContent.includes(' '+(p*2)+' '));
  }
 }
}
console.log('Checked 64 views across 2 epochs, 4 metrics, and 8 doses.');
