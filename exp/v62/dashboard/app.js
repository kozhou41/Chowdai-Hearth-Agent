'use strict';
const $ = id => document.getElementById(id);
const esc = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
function icon(name){
  const svg=lucide.createElement(lucide.icons[name]);
  svg.classList.add('lucide');
  svg.setAttribute('aria-hidden','true');
  return svg.outerHTML;
}
lucide.createIcons();
const colors = ['#256df5','#fa7149','#8857dc','#079e88','#d64c91','#ca8b13','#398ea8'];
const palette = new Map(), chosen = new Set();
const fmt = n => n.toLocaleString('zh-CN');
const pct = n => (100*n).toFixed(2)+'%';
const numeric = v => typeof v==='string' && v.trim() ? Number(v) : typeof v==='number'?v:NaN;
const flag=v=>v===true||v==='True'||v==='true';
function advantage(s){
  if(s.rl_algo==='self_search'){
    const k=numeric(s.search_rollout_k), m=numeric(s.search_gumbel_m);
    const gate=numeric(s.search_spread_gate), rand=numeric(s.search_random_prob);
    return ['SelfSearch',[Number.isFinite(k)&&'K'+k,Number.isFinite(m)&&'M'+m].filter(Boolean).join(' '),
      Number.isFinite(gate)&&'Gate '+gate,rand>0&&'Rand '+Math.round(rand*100)+'%',
      flag(s.eval_cross_decks)&&'交叉配对',s.lr!=null&&'LR '+s.lr].filter(Boolean).join(' · ');
  }
  const actor=numeric(s.lam_turn), critic=numeric(s.critic_lam);
  const parts=[s.adv_mode?.toUpperCase()];
  if(['gae','hybrid'].includes(s.adv_mode)){
    const separate=Number.isFinite(critic)&&critic>=0&&critic!==actor;
    const values=[actor,separate?critic:NaN].filter(Number.isFinite);
    if(values.length){
      if(s.adv_mode==='gae')parts.pop();
      parts.push('GAE λ '+values.join(' / '));
    }
  }else if(s.td_weight>0 && Number.isFinite(critic)){
    const lambda=critic<0?actor:critic;
    if(Number.isFinite(lambda))parts.push('Critic GAE λ '+lambda);
  }
  if(s.rl_algo==='vqp')parts.unshift('VQP');
  if(s.rl_algo==='dueling_q')parts.unshift('Dueling-Q');
  if(s.lr!=null)parts.push('LR '+s.lr);
  return parts.filter(Boolean).join(' · ');
}
const label = id => id.replace(/^ppo-stage2-/i,'').replace(/[-_]/g,' ').replace(/\b\w/g,c=>c.toUpperCase());
let runs=[], initialized=false, paused=false, busy=false, rows=[], sort=6, direction=-1;
const cards = [...document.querySelectorAll('article')];
for(const card of cards) card.insertAdjacentHTML('beforeend','<div class="score"></div><div class="plot"></div>');

function sidebar(){
  const list=$('runs'), term=$('filter').value.toLowerCase();
  const ids=JSON.stringify(runs.map(r=>r.id));
  if(list.dataset.ids!==ids){
    list.dataset.ids=ids;
    const old=new Map([...list.children].map(el=>[el.dataset.id,el]));
    for(const r of runs){
      let el=old.get(r.id);
      if(!el){
        el=document.createElement('label');
        el.className='run';
        el.dataset.id=r.id;
        el.style.setProperty('--c',r.color);
        el.innerHTML='<input type="checkbox"><span><b></b><small></small></span>';
        el.querySelector('b').textContent=label(r.id);
        el.firstChild.checked=chosen.has(r.id);
        el.firstChild.onchange=e=>{
          if(e.target.checked) chosen.add(r.id); else chosen.delete(r.id);
          sidebar(); charts(); table('run');
        };
      }
      old.delete(r.id);
      list.append(el);
    }
    old.forEach(el=>el.remove());
  }
  runs.forEach((r,i)=>{
    const el=list.children[i], s=r.settings;
    el.hidden=false;
    el.style.display=(r.id+' '+label(r.id)).toLowerCase().includes(term)?'':'none';
    el.title=[r.id,...Object.entries(s).map(([k,v])=>k+' = '+v)].join('\n');
    el.querySelector('small').textContent=advantage(s)||r.id;
  });
  $('count').textContent='已选 '+runs.filter(r=>chosen.has(r.id)).length+' / '+runs.length;
}
function stats(items=[]){
  let n=0, wins=0;
  for(const x of items){n+=x.n; wins+=x.w+x.d/2}
  return {n,rate:n?wins/n:null};
}
function weightedValue(m,s){
  if(s?.rl_algo==='self_search')return null;
  const kl=numeric(s.kl_coef), ent=numeric(s.ent_coef);
  if(![kl,ent,m.loss,m.pg,m.ref_kl,m.entropy,m.policy_rows,m.rows].every(Number.isFinite)||m.rows<=0)return null;
  return m.loss-(m.pg+kl*m.ref_kl-ent*m.entropy)*m.policy_rows/m.rows;
}
const pending=r=>r.iter>0&&!r.trained&&!r.evaluating&&!Object.keys(r.metrics).length;
const title=r=>r.iter?'第 '+r.iter+' 轮'+(pending(r)?'（待出结果）':''):'基线 0';
const plans=new Map([['ppo-stage2-a0-turn',8],['ppo-stage2-a3-step',8]]);
const samples=new Map();
function validation(run,plan){
  const s=run.settings, a0=label(run.id)==='A0 Turn'&&s.eval_every==null&&s.eval_iters==null&&s.eval_seeds==null;
  const perSeed=flag(s.eval_cross_decks)?4:2;
  const perTrack=perSeed*numeric(s.eval_seeds??(a0?200:null));
  const both=s.eval_mode==='both', target=both?2*perTrack:perTrack;
  const evalCount=r=>stats(r?.eval).n+(both?stats(r?.eval_search).n:0);
  const hasEval=r=>r.eval?.length||(both&&r.eval_search?.length)||Number.isFinite(r.metrics.overall);
  const schedule=new Set(String(s.eval_iters??(a0?'2,4,8':'')).split(',').map(Number)
    .filter(i=>Number.isInteger(i)&&i>0&&(!plan||i<=plan)));
  const every=numeric(s.eval_every??1);
  if(!(target>0)||(!schedule.size&&!(every>0))){
    const latest=run.rounds.findLast(r=>r.iter>0&&hasEval(r));
    if(!latest) return {name:'验证未启用',detail:'',ratio:0};
    return {name:'补充验证',detail:'第 '+latest.iter+' 轮 · 已收录 '+fmt(evalCount(latest))+' 局',ratio:0};
  }
  const count=schedule.size||(plan?Math.floor(plan/every):null);
  const rounds=run.rounds.filter(r=>r.iter>0&&(schedule.size?schedule.has(r.iter):r.iter%every===0)
    &&(r.evaluating||hasEval(r)));
  const done=rounds.filter(r=>target>0&&evalCount(r)>=target).length;
  const last=rounds.at(-1), n=evalCount(last);
  const complete=count>0&&done===count;
  const status=complete?'已完成':!last?'待验证':n>=target?'本轮完成':
    Number.isFinite(last.metrics.overall)?'同步中':'评测中';
  const detail=last?'第 '+last.iter+' 轮 '+fmt(n)+'/'+(target>0?fmt(target):'—')+' 局'+
    (both?'（纯 '+fmt(stats(last.eval).n)+' · 搜 '+fmt(stats(last.eval_search).n)+'）':'')+
    (target>0?' · '+(100*n/target).toFixed(1)+'%':''):'';
  return {name:'验证 '+done+(count==null?'':'/'+count)+' 轮 · '+status,detail,
    iter:last?.iter,n,ratio:Math.min(1,n/target)};
}
function stage(name,status,iter,n,total,unit){
  const ratio=total>0?Math.min(1,n/total):0;
  const detail=iter?'第 '+iter+' 轮'+(n>=0?' '+fmt(n)+(total>0?'/'+fmt(total):'')+' '+unit:'')+
    (total>0?' · '+(100*ratio).toFixed(1)+'%':''):'';
  return {name:status===name+'中'?status:name+' · '+status,detail,iter,n,ratio};
}
function metricSpeed(m){
  return numeric(m.train_steps_per_s)>0?numeric(m.train_steps_per_s):
    numeric(m.train_wall_s)>0?numeric(m.optimizer_steps)/numeric(m.train_wall_s):NaN;
}
function trainingProgress(rounds,done){
  const valid=p=>p.step>0&&p.step<=p.total&&Number.isFinite(p.elapsed_s)&&p.elapsed_s>0;
  const round=rounds.findLast(r=>r.steps?.some(valid));
  const stopped=r=>numeric(r?.metrics.early_stops)>0;
  const summary=done.findLast(r=>stopped(r)||numeric(r.metrics.optimizer_steps)>0||metricSpeed(r.metrics)>0);
  if(!round||summary?.iter>round.iter){
    const last=round?summary:done.at(-1), n=numeric(last?.metrics.optimizer_steps);
    const early=stopped(last);
    const result=stage('训练',early?'提前停止（KL）':last?'已完成':'等待训练',last?.iter,n,early?null:n,'步');
    if(last&&!early)result.ratio=1;
    const source=done.findLast(r=>metricSpeed(r.metrics)>0);
    if(source){
      result.speed=metricSpeed(source.metrics);
      result.source='第 '+source.iter+' 轮均速';
    }
    return result;
  }
  const end=round.steps.findLast(valid);
  const finished=!pending(round)||end.step===end.total;
  const result=stage('训练',stopped(round)?'提前停止（KL）':finished?'已完成':'训练中',round.iter,end.step,end.total,'步');
  const start=!finished&&round.steps.find(p=>valid(p)&&p.total===end.total&&p.step<end.step&&
    end.elapsed_s-p.elapsed_s>=30&&end.elapsed_s-p.elapsed_s<=60);
  result.speed=start?(end.step-start.step)/(end.elapsed_s-start.elapsed_s):end.step/end.elapsed_s;
  result.source=start?'近期均速':'本轮均速';
  return result;
}
function snapshot(run){
  const s=run.settings, rounds=run.rounds.filter(r=>r.iter>0);
  const done=rounds.filter(r=>!pending(r));
  const plan=numeric(s.iters)>0?numeric(s.iters):plans.get(run.id);
  const count=r=>['legacy','self','pool'].reduce((n,k)=>n+stats(r.train?.[k]).n,0);
  const sampler=rounds.findLast(r=>count(r)>0||pending(r)&&!r.steps?.length);
  const games=sampler?count(sampler):0;
  const target=2*numeric(s.seeds_per_iter)*numeric(s.group_k);
  const sampling=games>0&&pending(sampler)&&!sampler.steps?.length&&!(games>=target);
  const sample=stage('采样',sampling?'采样中':games?'已完成':'等待数据',sampler?.iter,games,target,'局');
  // Cached shards measure read time, not generation time.
  const avg=done.findLast(r=>numeric(r.metrics.games_per_hr)>0);
  if(avg&&!/^gae-(turn-a0|step-a[123])$/i.test(run.id)){
    sample.speed=numeric(avg.metrics.games_per_hr);
    sample.source='第 '+avg.iter+' 轮均速';
  }
  return {done:done.length,plan,sampling,sample,training:trainingProgress(rounds,done),
    validation:validation(run,plan)};
}
function observe(run,t){
  const {sample,sampling,validation}=run.progress;
  measure('sample:'+run.id,sample,sampling,t);
  measure('eval:'+run.id,validation,validation.iter&&validation.ratio<1,t);
}
function measure(key,stage,active,t){
  const {iter,n}=stage;
  delete stage.live;
  if(paused||!active||!Number.isFinite(t)){
    samples.delete(key);
    return;
  }
  let points=samples.get(key)||[];
  const prev=points.at(-1);
  if(prev&&(prev.iter!==iter||t<prev.t||t-prev.t>12||n<prev.n))points=[];
  if(points.at(-1)?.t===t)return;
  points=points.filter(p=>t-p.t<=60);
  points.push({iter,t,n});
  samples.set(key,points);
  const first=points[0], dt=t-first.t;
  if(dt>=15&&points.some(p=>p.n<n&&t-p.t<=15)){
    stage.live=(n-first.n)*3600/dt;
  }
}
function progressRow(run){
  const {done,plan,sample,training,validation}=run.progress;
  function bar({name,detail,ratio,live,speed,source},unit){
    const value=live??speed;
    const rate=Number.isFinite(value)&&value>0?
      fmt(unit==='局/小时'?Math.round(value):value)+' '+unit+' · '+(live?'实时':source):'—';
    return '<div class="phase"><b>'+esc(name)+'</b><small>'+esc(detail)+'</small>'+
      '<i style="--fill:'+pct(ratio)+'"></i><small>'+esc(rate)+'</small></div>';
  }
  return '<div class="progressRow" style="--c:'+run.color+'"><div><b class="tag">'+esc(label(run.id))+
    '</b><small>已训练 '+done+(plan?'/'+plan:'')+' 轮</small></div>'+
    bar(sample,'局/小时')+bar(training,'步/秒')+bar(validation,'局/小时')+'</div>';
}
function clearLive(){
  samples.clear();
  for(const {progress} of runs){
    delete progress.sample.live;
    delete progress.validation.live;
  }
  $('progress').innerHTML=runs.filter(r=>chosen.has(r.id)).map(progressRow).join('');
}
function point(r,k,s){
  const m=r.metrics, i=r.iter;
  if(!k){
    const key=$('loss').value;
    return {i,v:key==='value_loss'?weightedValue(m,s):m[key],round:r};
  }
  if(k===2){
    const d=evalTrackData(r,s,$('evalTrack')?.value||'auto'), a=stats(d.items);
    const official=Number.isFinite(d.logged);
    return {i,v:official?d.logged:a.rate,n:a.n,round:r,official,meta:d.meta,tag:d.tag};
  }
  const a=stats(r.train.legacy), official=Number.isFinite(m.legacy_winrate);
  return {i,v:official?m.legacy_winrate:a.rate,n:official?m.legacy_games??a.n:a.n,round:r};
}
function evalTrackData(r,s,track){
  const both=s?.eval_mode==='both', searchOnly=s?.eval_mode==='search', m=r.metrics;
  const primary={items:r.eval||[],logged:m.overall,meta:r.eval_meta||{},tag:''};
  if(track==='auto'){
    if(!both)return primary;
    track=r.eval_search?.length||Number.isFinite(m.eval_search_overall)||Number.isFinite(m.overall)?'search':'pure';
  }
  if(track==='pure'){
    if(searchOnly)return {items:[],logged:NaN,meta:{},tag:'纯策略'};
    return {...primary,logged:both?m.eval_pure_overall:m.overall,tag:'纯策略'};
  }
  if(searchOnly)return {...primary,tag:'带搜索'};
  return {items:r.eval_search||[],logged:both?m.eval_search_overall??m.overall:m.eval_search_overall,
    meta:r.eval_search_meta||{},tag:'带搜索'};
}
function crossNote(meta,includeCI=false){
  const c=meta?.cross_stats;
  if(!c)return '';
  const parts=[], ci=c.ci95;
  if([c.mirror_gains,c.mirror_losses,c.mirror_ties].every(Number.isFinite))
    parts.push('镜像 +'+c.mirror_gains+'/-'+c.mirror_losses+'/='+c.mirror_ties);
  if(includeCI&&Array.isArray(ci)&&ci.length===2&&ci.every(Number.isFinite))
    parts.push('CI ['+ci.map(pct).join(', ')+']');
  if(Number.isFinite(c.mcnemar_p))parts.push('p='+Number(c.mcnemar_p.toPrecision(3)));
  return parts.join(' · ');
}
let hover=null;
function hideTip(){
  hover?.box.querySelector('.guide')?.replaceChildren();
  hover=null;
  $('tip').hidden=true;
}
for(const event of ['scroll','resize','blur'])window.addEventListener(event,hideTip,true);
function placeTip(tip,mx,my,px,ys){
  const W=document.documentElement.clientWidth,H=innerHeight,gap=14;
  const right=Math.max(mx,px)+gap,left=Math.min(mx,px)-gap;
  const below=Math.max(my,...ys)+gap,above=Math.min(my,...ys)-gap;
  tip.style.visibility='hidden';
  tip.style.maxHeight='';
  tip.hidden=false;
  const {width:w,height:h}=tip.getBoundingClientRect();
  const clamp=(v,max)=>Math.max(6,Math.min(max-6,v));
  let x,y;
  if(right+w<=W-6||left-w>=6){
    x=right+w<=W-6?right:left-w;
    y=clamp(my+gap+h<=H-6?my+gap:my-gap-h,H-h);
  }else{
    x=clamp(mx-w/2,W-w);
    const down=H-below>=above;
    const room=(down?H-below:above)-6;
    tip.style.maxHeight=Math.max(0,room)+'px';
    y=down?below:above-tip.offsetHeight;
  }
  Object.assign(tip.style,{left:x+'px',top:y+'px',visibility:'visible'});
}
function charts(){
  const selected=runs.filter(r=>chosen.has(r.id));
  $('progress').innerHTML=selected.map(progressRow).join('');
  $('tip').hidden=true;
  if(!$('loss').dataset.manual && selected.some(r=>r.rounds.some(x=>x.steps?.length&&pending(x))))$('loss').value='steps';
  const latest=selected.map(r=>r.rounds.findLast(x=>x.steps?.length));
  $('legend').innerHTML=selected.map((r,j)=>{
    const a=latest[j], suffix=$('loss').value!=='steps'?'':a?' · '+title(a)+' · '+a.steps.at(-1).step+'/'+a.steps.at(-1).total+' 步':' · 暂无步数据';
    return '<span class="tag" style="--c:'+r.color+'">'+esc(label(r.id)+suffix)+'</span>';
  }).join('');
  cards.forEach((card,k)=>{
    const stepView=!k&&$('loss').value==='steps';
    const series=selected.map((r,j)=>({...r,points:stepView?
      (latest[j]?.steps||[]).map(p=>({i:p.step,v:p.loss,total:p.total,round:latest[j]})):
      r.rounds.map(x=>point(x,k,r.settings)).filter(p=>Number.isFinite(p.v))}));
    const all=series.flatMap(s=>s.points), box=card.lastChild, score=card.children[1];
    const first=series.find(s=>s.points.length), last=first?.points.at(-1);
    const loss=$('loss').value;
    const percent=k||['gate_trigger_frac','gate_random_frac'].includes(loss);
    const pp=['adv_mae_pp','adv_spread_pp'].includes(loss);
    const value=v=>percent?pct(v):pp?v.toFixed(2)+' pp':Math.abs(v)<.001 && v?v.toPrecision(3):v.toFixed(4);
    const note=p=>title(p.round)+(p.tag?' · '+p.tag:'')+(stepView?' · '+p.i+'/'+p.total+' 步':
      p.official?' · 评测汇总':p.n?' · 已收录 '+fmt(p.n)+' 局':'');
    score.innerHTML=last?'<b style="color:'+first.color+'">'+value(last.v)+'</b><span>'+note(last)+'</span>':'<b>—</b>';
    box.onpointermove=box.onpointerdown=null;
    if(!last){box.innerHTML='<div class="empty">'+(!selected.length?'请选择实验':stepView?'暂无步级损失样本':'暂无该指标')+'</div>';return}
    const w=box.clientWidth,h=box.clientHeight,L=k?58:62,R=w-20,B=h-30;
    const iters=[...new Set(all.map(p=>p.i))].sort((a,b)=>a-b);
    const min=iters[0],max=iters.at(-1);
    const x=i=>L+(R-L)*(max===min ? .5 : (i-min)/(max-min));
    const vals=all.map(p=>p.v);
    let lo=Math.min(...vals),hi=Math.max(...vals);
    const pad=Math.max((hi-lo)*.17,k ? .002 : Math.abs(hi)*.0001,hi===lo ? (k ? .025 : Math.abs(hi)*.1||.01) : 1e-10);
    lo-=pad;hi+=pad;
    if(percent||['eot_auc','turn0_auc','clip_frac'].includes(loss)){lo=Math.max(0,lo);hi=Math.min(1,hi)}
    const y=v=>10+(hi-v)/(hi-lo)*(B-10);
    const axis=stepView?'步数':'轮次';
    let svg='<svg role="img" aria-label="按'+axis+'变化">';
    for(let j=0;j<=4;j++){
      const v=lo+(hi-lo)*j/4, t=y(v);
      const tick=percent||pp?value(v):Number(v.toFixed(Math.min(9,Math.max(2,Math.ceil(-Math.log10(hi-lo))+1))));
      svg+='<path stroke="#dfe5ed" stroke-dasharray="3 4" d="M'+L+' '+t+'H'+R+'"/><text x="'+(L-9)+'" y="'+(t+4)+'" text-anchor="end">'+tick+'</text>';
    }
    let previous=-Infinity;
    for(const i of iters){
      if(i!==max && (x(i)-previous<32 || R-x(i)<30))continue;
      previous=x(i);
      svg+='<text x="'+x(i)+'" y="'+(B+20)+'" text-anchor="middle">'+i+'</text>';
    }
    svg+='<text x="4" y="'+(B+20)+'">'+axis+'</text>';
    for(const s of series){
      if(!s.points.length)continue;
      svg+='<polyline stroke="'+s.color+'" stroke-width="2.2" stroke-linejoin="round" fill="none" points="'+s.points.map(p=>x(p.i)+','+y(p.v)).join(' ')+'"/>';
      for(const p of s.points) svg+='<circle cx="'+x(p.i)+'" cy="'+y(p.v)+'" r="'+(s.points.length>50?2:3.8)+'" stroke="white" stroke-width="1.5" fill="'+s.color+'"/>';
    }
    box.innerHTML=svg+'<g class="guide" pointer-events="none"></g></svg>';
    const tip=$('tip');
    box.onpointermove=box.onpointerdown=({clientX,clientY,pointerType})=>{
      const rect=box.getBoundingClientRect(),mx=clientX-rect.left,my=clientY-rect.top;
      const slop=pointerType==='touch'?14:8;
      if(mx<x(min)-slop||mx>x(max)+slop||my<10-slop||my>B+slop)return hideTip();
      hover={box,clientX,clientY,pointerType};
      const i=iters.reduce((a,b)=>Math.abs(x(a)-mx)<Math.abs(x(b)-mx)?a:b);
      const hits=series.map(s=>({s,p:s.points.find(p=>p.i===i)})).filter(a=>a.p);
      const px=x(i),ys=hits.map(({p})=>y(p.v));
      box.querySelector('.guide').innerHTML='<path stroke="#8291a6" d="M'+px+' 10V'+B+'"/>'+
        hits.map(({s},j)=>'<circle cx="'+px+'" cy="'+ys[j]+'" r="5" fill="'+s.color+'" stroke="white" stroke-width="2"/>').join('');
      const common=hits.every(({p})=>p.round.iter===hits[0].p.round.iter);
      const timing=!k||!i?'':k===1?' · 更新前采样':' · 更新后验证';
      const heading=stepView?(common?title(hits[0].p.round)+' · ':'')+'第 '+i+' 步':
        (i?'第 '+i+' 轮':'基线 0')+timing;
      const limit=Math.max(2,Math.min(12,Math.floor((innerHeight-210)/44)));
      tip.innerHTML='<b>'+heading+'</b>'+hits.slice(0,limit).map(({s,p})=>{
        const extra=stepView?(common?'':'第 '+p.round.iter+' 轮'):p.official?'汇总':p.n?fmt(p.n)+' 局':'';
        return '<div class="tag" style="--c:'+s.color+'"><span>'+esc(label(s.id))+'</span><small>'+
          [p.tag,extra].filter(Boolean).join(' · ')+'</small><b>'+value(p.v)+'</b></div>'+
          (crossNote(p.meta)?'<small>'+crossNote(p.meta)+'</small>':'');
      }).join('')+(hits.length>limit?'另有 '+(hits.length-limit)+' 个实验':'');
      placeTip(tip,clientX,clientY,rect.left+px,ys.map(v=>rect.top+v));
    };
    box.onpointerleave=box.onpointercancel=hideTip;
  });
  if(hover){
    const {box,clientX,clientY}=hover;
    if(box.onpointermove&&box.contains(document.elementFromPoint(clientX,clientY)))box.onpointermove(hover);
    else hideTip();
  }
}

function options(id,items,reset=false){
  const el=$(id), key=JSON.stringify(items), old=el.value;
  if(key!==el.dataset.key){
    el.dataset.key=key;
    el.replaceChildren(...items.map(([v,t])=>new Option(t,v)));
    if(items.some(([v])=>String(v)===old))el.value=old;
  }
  if(reset)el.selectedIndex=0;
}
const sources=[['legacy','Legacy'],['self','自对弈'],['pool','模型池']];
const names=['卡组','实验','训练本轮','局数','训练累计','局数','验证本轮','局数','验证累计','局数'];
const hasGames=items=>items?.some(x=>x.n>0);
function games(items,seat){
  return (items||[]).filter(x=>x.n>0&&(!seat||x.seat===seat));
}
function collect(rounds,get,iter,seat){
  const decks=new Map();
  let count=0;
  for(const r of rounds){
    if(iter==null||r.iter>iter)break;
    if(!r.iter&&iter!==0)continue;
    for(const x of games(get(r),seat)){
      if(!decks.has(x.deck))decks.set(x.deck,[[],[]]);
      const [current,total]=decks.get(x.deck);
      if(r.iter===iter){current.push(x);count+=x.n}
      if(r.iter>0)total.push(x);
    }
  }
  const round=rounds.find(r=>r.iter===iter);
  const summary=iter==null?'暂无明细':(round?title(round):'第 '+iter+' 轮')+
    (count?' · 已收录 '+fmt(count)+' 局':' · 暂无明细');
  return {decks,iter,summary};
}
const heads=names.map((name,i)=>{
  const th=document.createElement('th'), btn=document.createElement('button');
  btn.onclick=()=>{
    direction=sort===i?-direction:i?-1:1;
    sort=i;
    table();
  };
  th.append(btn);
  document.querySelector('thead tr').append(th);
  return btn;
});
function table(reset=''){
  const selected=runs.filter(r=>chosen.has(r.id)), multi=selected.length>1;
  const seat=+$('seat').value, old=$('source').value;
  const available=sources.filter(([key])=>selected.some(run=>run.rounds.some(r=>hasGames(r.train[key]))));
  options('source',available);
  $('source').disabled=!available.length;
  const src=$('source').value;
  const track=$('evalTrack').value;
  function picker(id,getForRun){
    const lists=selected.map(run=>run.rounds.filter(r=>hasGames(getForRun(r,run))));
    const rounds=[...new Map(lists.flat().map(r=>[r.iter,r])).values()].sort((a,b)=>b.iter-a.iter);
    const latest=!rounds.length?'暂无明细':multi?'各自最新':'最新 · '+title(rounds[0]);
    const fixedRounds=multi?rounds:rounds.slice(1);
    options(id,[['',latest],...fixedRounds.map(r=>[r.iter,multi&&r.iter?'第 '+r.iter+' 轮':title(r)])],
      reset==='run'||(id==='train'&&(reset==='source'||old!==src)));
    $(id).disabled=!rounds.length;
    const value=$(id).value;
    return selected.map((run,i)=>collect(run.rounds,r=>getForRun(r,run),value===''?lists[i].at(-1)?.iter:+value,seat));
  }
  const train=picker('train',r=>r.train[src]), validation=picker('eval',(r,run)=>evalTrackData(r,run.settings,track).items);
  const q=$('query').value.trim().toLowerCase();
  const source=$('source').selectedOptions[0]?.text||'训练';
  rows=[];
  $('summary').textContent=selected.map((run,i)=>{
    const a=train[i], b=validation[i];
    for(const name of new Set([...a.decks.keys(),...b.decks.keys()])){
      if(!name.toLowerCase().includes(q))continue;
      const values=[a,b].flatMap(side=>(side.decks.get(name)||[[],[]]).flatMap(items=>{
        const s=stats(items);
        return [s.rate,s.n||null];
      }));
      rows.push([name,run.id,...values,a.iter,b.iter]);
    }
    const round=run.rounds.find(r=>r.iter===b.iter);
    const active=round&&evalTrackData(round,run.settings,track);
    return [label(run.id)+' · '+source+' '+a.summary+'　|　验证 '+b.summary,
      active?.tag,crossNote(active?.meta,true)].filter(Boolean).join(' · ');
  }).join('\n');
  heads[1].parentElement.hidden=!multi;
  if(!multi&&sort===1){sort=6;direction=-1}
  rows.sort((a,b)=>{
    const x=a[sort],y=b[sort];
    if(x==null||y==null)return Number(x==null)-Number(y==null);
    return direction*(sort>1?x-y:x.localeCompare(y,'zh-CN'));
  });
  heads.forEach((btn,i)=>{
    const order=i===sort?(direction>0?'ArrowUp':'ArrowDown'):'ArrowUpDown';
    if(btn.dataset.order!==order){
      btn.dataset.order=order;
      btn.innerHTML=names[i]+icon(order);
    }
  });
  $('total').textContent=new Set(rows.map(([name])=>name)).size+' 套';
  $('csv').disabled=!rows.length;
  const icons=['Flame','Snowflake','Crown','Gem','Zap','Moon','Leaf','Shield','Sun','Ghost','Feather','WandSparkles'];
  function rate(v){
    return v==null?'—':'<div class="rate"><span>'+pct(v)+'</span><div style="--w:'+pct(v)+'"></div></div>';
  }
  document.querySelector('tbody').innerHTML=rows.map(([name,id,...values],index)=>{
    const experiment=multi?'<td class="experiment" title="'+esc(id)+'">'+esc(label(id))+'</td>':'';
    const cells=values.slice(0,8).map((v,i)=>'<td class="'+(i>=4?'validation':'training')+'">'+
      (i%2?(v==null?'—':fmt(v)):rate(v))+'</td>').join('');
    const h=[...name].reduce((h,c)=>(h*31+c.codePointAt(0))>>>0,0);
    return '<tr data-index="'+index+'"><td><button class="deck" aria-haspopup="dialog"><i style="--c:'+colors[h%colors.length]+'">'+icon(icons[h%icons.length])+
      '</i><span>'+esc(name)+'</span></button></td>'+experiment+cells+'</tr>';
  }).join('')||'<tr><td colspan="'+(multi?10:9)+'"><div class="empty">'+
    (!selected.length?'请选择实验':q?'没有匹配的卡组':'暂无卡组明细')+'</div></td></tr>';
  if($('history').open)renderHistory();
}
function renderHistory(){
  const run=runs.find(r=>r.id===$('history').dataset.run&&chosen.has(r.id));
  if(!run){$('history').close();return}
  const deck=$('deckName').textContent, seat=+$('seat').value;
  const track=$('evalTrack').value;
  const tags=new Set(run.rounds.map(r=>evalTrackData(r,run.settings,track)).filter(d=>d.items.length).map(d=>d.tag));
  $('context').textContent=[label(run.id),run.settings.eval_mode==='both'&&[...tags].join(' / '),$('source').selectedOptions[0]?.text,$('seat').selectedOptions[0]?.text].filter(Boolean).join(' · ');
  const totals=[[],[]];
  function cell(items){
    const {rate,n}=stats(items);
    if(!n)return '<span>—</span>';
    return '<span>'+pct(rate)+' <small>'+fmt(n)+' 局</small><meter min="0" max="1" value="'+rate+'"></meter></span>';
  }
  $('roundList').innerHTML=run.rounds.map(r=>{
    const cells=[r.train[$('source').value],evalTrackData(r,run.settings,track).items].map((items,i)=>{
      const current=games(items,seat).filter(x=>x.deck===deck);
      if(r.iter>0)totals[i].push(...current);
      return cell(current)+cell(totals[i]);
    });
    return '<div class="trend"><span>'+(r.iter||'基线')+
      (pending(r)?' <small>待出结果</small>':'')+'</span>'+cells.join('')+'</div>';
  }).join('')||'暂无轮次';
}
document.querySelector('tbody').onclick=e=>{
  const row=e.target.closest('tr[data-index]');
  if(!row)return;
  const [name,id]=rows[row.dataset.index];
  $('history').dataset.run=id;
  $('deckName').textContent=name;
  renderHistory();
  $('history').showModal();
  $('history').scrollTop=0;
};
$('csv').onclick=()=>{
  const tracks=new Map(runs.map(run=>[run.id,new Map(run.rounds.map(r=>
    [r.iter,evalTrackData(r,run.settings,$('evalTrack').value).tag||'主验证']))]));
  const quote=x=>'"'+String(x??'').replace(/^\s*[=+@\-\t\r]/,"'$&").replaceAll('"','""')+'"';
  const columns=['卡组','实验',...['训练本轮','训练累计','验证本轮','验证累计'].flatMap(k=>[k+'胜率',k+'局数']),
    '训练轮','验证轮','训练源','先后手','验证口径'];
  const values=rows.map(r=>[...r.map((x,i)=>x!=null&&[2,4,6,8].includes(i)?pct(x):x),
    $('source').value,$('seat').selectedOptions[0].text,tracks.get(r[1])?.get(r[11])]);
  const csv=[columns,...values].map(row=>row.map(quote).join(',')).join('\r\n');
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob(['\uFEFF',csv],{type:'text/csv;charset=utf-8'}));
  a.download=(heads[1].parentElement.hidden?rows[0][1]:'多实验')+'-'+($('source').value||'验证')+'-卡组.csv';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
$('filter').oninput=sidebar;
$('evalTrack').onchange=()=>{charts();table('eval')};
$('loss').onchange=()=>{$('loss').dataset.manual='1';charts()};
$('query').oninput=()=>table();
for(const id of ['source','train','eval','seat'])$(id).onchange=()=>table(id);
function status(ok){
  $('live').textContent=paused?'已暂停':ok?'实时':'连接失败';
  $('live').className=!paused&&ok?'ok':'';
}
async function refresh(manual=false){
  if(busy||paused&&!manual)return;
  busy=true;
  try{
    const response=await fetch('/api/data');
    if(!response.ok)throw Error(response.status);
    const data=await response.json();
    if(paused&&!manual)return;
    runs=data.runs.sort((a,b)=>(b.started||b.updated)-(a.started||a.updated)||a.id.localeCompare(b.id));
    for(const r of runs){
      if(!palette.has(r.id))palette.set(r.id,colors[palette.size%colors.length]);
      r.color=palette.get(r.id);
      r.rounds.sort((a,b)=>a.iter-b.iter);
      r.progress=snapshot(r);
      observe(r,data.updated);
    }
    if(!initialized&&runs.length){
      chosen.add(runs[0].id);
      initialized=true;
    }
    sidebar();charts();table();
    document.querySelector('time').textContent=new Date(data.updated*1000).toLocaleTimeString('zh-CN',{hour12:false});
    status(true);
  }catch(e){status(false);clearLive();console.error(e)}
  finally{busy=false}
}
$('pause').onclick=()=>{
  paused=!paused;
  if(paused)clearLive();
  $('pause').innerHTML=icon(paused?'Play':'Pause');
  $('pause').title=paused?'恢复刷新':'暂停刷新';
  status(true);
  if(!paused)refresh();
};
$('refresh').onclick=()=>refresh(true);
new ResizeObserver(charts).observe($('charts'));
table();
refresh();
setInterval(refresh,5000);
