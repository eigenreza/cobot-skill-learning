import {useEffect,useRef,useState,type ReactNode} from "react";
import {Experiments,WorkspaceStarts,experiments} from "./Guide";

import type {Physics} from "./physics";

import type {RobotScene} from "./scene";

import type {BrowserPolicy} from "./policy";

import {RollingMonitor,actionSpread} from "./monitor";
import {ScriptedHelper} from "./helper";
import {SeparationFilter,humanPosition,type SafetyGeometry,type SafetyMode,type HumanPath} from "./safety";
import {history} from "./observation";
import {ActionScheduler, StopReplanner, type ExecutionScheme} from "./execution";
import {taskProgress,statusIcons,canShowDoubt,guideDismissed,dismissGuide,browserStorage,VisibleRates} from "./legibility";



type ModelInfo={file:string;bytes:number;sha256:string;horizon:number;execute:number;practice_episodes?:number;practice_budget?:number;practice_method?:string;noise_std?:number;demonstrations?:number};
function ControlGroup({id,label,value,reveal=false,children}:{id:string;label:string;value:string;reveal?:boolean;children:ReactNode}){
  const [open,setOpen]=useState(reveal);
  useEffect(()=>{if(reveal)setOpen(true);},[reveal]);
  return <details id={id} className="control-group" open={open} onToggle={event=>setOpen(event.currentTarget.open)}><summary><span>{label}</span><small>{value}</small></summary><div className="control-group-content">{children}</div></details>;
}

function LiveDesktop({task,setTask,policy,setPolicy,available}:{task:string;setTask:(x:string)=>void;policy:string;setPolicy:(x:string)=>void;available:Record<string,ModelInfo>}) {

  const host=useRef<HTMLDivElement>(null);
  const parameters=new URLSearchParams(location.search);
  const experiment=experiments.find(item=>item.id===parameters.get("experiment")&&item.task===task&&item.policy===policy);

  const runtime=useRef<{physics:Physics;scene:RobotScene;policy?:BrowserPolicy;rtc?:BrowserPolicy;density?:BrowserPolicy}|undefined>(undefined);

  const [loading,setLoading]=useState("Loading the workspace");

  const [error,setError]=useState("");
  const [attempt,setAttempt]=useState(0);
  const [guideOpen,setGuideOpen]=useState(()=>!guideDismissed(browserStorage()));
  const [humanInteracted,setHumanInteracted]=useState(false);

  const [playing,setPlaying]=useState(parameters.get("play")!=="0"&&!matchMedia("(prefers-reduced-motion: reduce)").matches);

  const [delay,setDelay]=useState(Math.max(0,Math.min(300,Number(parameters.get("delay"))||0)));

  const [scheme,setScheme]=useState<ExecutionScheme>(["wait","switch","rtc"].includes(parameters.get("execution")??"")?parameters.get("execution") as ExecutionScheme:"wait");

  const [safety,setSafety]=useState<SafetyMode>(["Off","Classic","Barrier","Path"].includes(parameters.get("safety")??"")?parameters.get("safety") as SafetyMode:task==="shared"?"Barrier":"Off");

  const [monitor,setMonitor]=useState(parameters.get("monitor")!=="0");

  const [paths,setPaths]=useState(parameters.get("paths")!=="0");

  const [bubble,setBubble]=useState(parameters.get("bubble")!=="0");

  const [doubt,setDoubt]=useState(parameters.get("doubt")!=="0");

  const [readout,setReadout]=useState({status:"Loading",seconds:0,latency:0,backend:"",done:0,failed:0,rate:0,frames:0,slow:false,score:0,calibrated:false,distance:Infinity,speedScale:1,speed:0,feasible:true,overlayX:20,overlayY:70,humanX:20,humanY:110,humanVisible:false,progress:"Measuring the task",progressDetail:"",success:false,visible:!document.hidden});

  const controls=useRef({playing,delay,scheme,paths,bubble,monitor,doubt,safety});controls.current={playing,delay,scheme,paths,bubble,monitor,doubt,safety};

  const resetToken=useRef(0);
  useEffect(()=>{const query=new URLSearchParams(location.search);
    for(const [name,value] of Object.entries({delay,execution:scheme,safety,monitor:Number(monitor),paths:Number(paths),bubble:Number(bubble),doubt:Number(doubt),play:Number(playing)}))query.set(name,String(value));
    window.history.replaceState(null,"",`?${query}`);
  },[delay,scheme,safety,monitor,paths,bubble,doubt,playing]);

  useEffect(()=>{
    let disposed=false,failed=false;
    let frame=0;
    let visibilityChanged=()=>{};
    const pending=new Set<Promise<void>>();
    let active:{physics:Physics;scene:RobotScene;policy?:BrowserPolicy;rtc?:BrowserPolicy;density?:BrowserPolicy}|undefined;
    setLoading("Loading the workspace");setError("");setReadout(value=>({...value,backend:"",latency:0}));
    async function start(){
      const [{Physics},{RobotScene}]=await Promise.all([import("./physics"),import("./scene")]);
      const actualTask=task==="insert"?"insert":"push";
      const physics=await Physics.create(actualTask,setLoading);
      if(disposed){physics.dispose();return;}
      const scene=new RobotScene(host.current!,physics,()=>setHumanInteracted(true));
      active={physics,scene};runtime.current=active;
      setLoading("Loading the policy");setReadout(value=>({...value,status:"Loading policy"}));
      const {BrowserPolicy}=await import("./policy");
      const loadPolicy=async(file:string,key:"policy"|"rtc"|"density")=>{
        const value=await BrowserPolicy.create(file);
        if(disposed){await value.dispose();throw Error("Workspace closed.");}
        if(active)active[key]=value;
        return value;
      };
      const [model,rtc,density,calibration,geometry,humanPaths]=await Promise.all([
        loadPolicy(`${actualTask}-${policy}.onnx`,"policy"),
        ["flow","flow-long","flow-noisy"].includes(policy)?loadPolicy(`${actualTask}-${policy}-rtc.onnx`,"rtc"):Promise.resolve(undefined),
        policy==="flow"?loadPolicy(`${actualTask}-monitor.onnx`,"density"):Promise.resolve(undefined),
        policy==="flow"?fetch(`${import.meta.env.BASE_URL}models/${actualTask}-monitor.json`).then(r=>r.json()):Promise.resolve(undefined),
        fetch(`${import.meta.env.BASE_URL}assets/${actualTask}-safety.json`).then(r=>r.json() as Promise<SafetyGeometry>),
        fetch(`${import.meta.env.BASE_URL}assets/human-paths.json`).then(r=>r.json() as Promise<HumanPath[]>)
      ]);
      if(disposed)return;
      const filter=new SeparationFilter(physics,geometry);
      if(task==="shared")physics.humanMotion=seconds=>humanPosition(humanPaths[0],seconds);
      Object.assign(active,{policy:model,rtc,density});
      scene.renderer.domElement.dataset.policy=policy;
      scene.renderer.domElement.dataset.task=actualTask;
      performance.mark("policy-ready");
      setLoading("");
      let previous=physics.observation();
      let currentScheme=controls.current.scheme;
      if(currentScheme==="rtc"&&!rtc)currentScheme="wait";
      let scheduler=new ActionScheduler(currentScheme,model.horizon);
      const replanner=new StopReplanner(geometry.path_stop_seconds??.5);
      let last=performance.now(),readAt=last,hiddenAt=0;
      const rates=new VisibleRates();rates.visibility(!document.hidden,last,physics.steps,scene.frames);
      let doneCount=0,failedCount=0;
      let epoch=resetToken.current,generation=0,ending=false,resetAt=0;
      let status="Working",latency=0,primaryLatency=0,score=0,alarmTicks=0,helper:ScriptedHelper|undefined;
      let separation={distance:Infinity,scale:1,speed:0,feasible:true,emergency:false};
      const watcher=new RollingMonitor(calibration?.thresholds??[Infinity,Infinity],calibration?.window??5,calibration?.rule??"both");
      function restart(){
        rates.reset(performance.now(),physics.steps,scene.frames);
        scheduler=new ActionScheduler(currentScheme,model.horizon);replanner.stoppedSteps=0;generation++;
        if(task==="shared")physics.humanMotion=seconds=>humanPosition(humanPaths[generation%humanPaths.length],seconds);
        previous=physics.observation();ending=false;status="Working";score=0;alarmTicks=0;helper=undefined;watcher.reset();
      }
      function request(observed:Float32Array){
        const engine=currentScheme==="rtc"?rtc!:model;
        const waiting=controls.current.delay;
        const delayTicks=Math.max(1,Math.ceil((waiting+latency)/50));
        const ticket=scheduler.begin(physics.steps,delayTicks);
        const owner=scheduler,version=generation;
        const input=history(previous,observed);
        const useRtc=currentScheme==="rtc";
        const operation=(async()=>{
          const started=performance.now();
          const chunk=await engine.sample(input,undefined,useRtc?ticket:undefined);
          primaryLatency=performance.now()-started;
          const samples:number[][][]=[];
          const stochastic=model.engine.inputNames.includes("noise");
          if((stochastic&&controls.current.paths)||(density&&(controls.current.monitor||controls.current.doubt))){
            if(!useRtc)samples.push(chunk);
            while(samples.length<4)samples.push(await model.sample(input));
          }
          const novelty=density&&samples.length?await density.novelty(input):undefined;
          latency=performance.now()-started;
          if(waiting)await new Promise(resolve=>setTimeout(resolve,waiting));
          if(disposed||version!==generation)return;
          const actions=chunk.length===1?Array.from({length:model.horizon},()=>[...chunk[0]]):chunk;
          ticket.ready=Math.max(ticket.ready,physics.steps);
          if(owner.scheme==="wait")owner.nextRequest=ticket.ready+owner.execute;
          if(!owner.complete(ticket,actions))return;
          if(novelty!==undefined)score=watcher.update(novelty,actionSpread(samples)).score;
          scene.showPaths([actions,...samples.slice(1)],({bc:0x0072b2,act:0xa15300,flow:0x008267,"flow-long":0x008267,"flow-noisy":0x008267,student:0x735bc1,practiced:0x008267} as Record<string,number>)[policy]);
        })().catch(()=>{if(!disposed){failed=true;setError("The policy stopped responding. Try loading the workspace again.");}});
        pending.add(operation);void operation.finally(()=>pending.delete(operation));
      }
      function tick(now:number){
        if(disposed||failed||document.hidden)return;
        scene.paths.visible=controls.current.paths;scene.bubble.visible=controls.current.bubble;
        const chosen=controls.current.scheme==="rtc"&&!rtc?"wait":controls.current.scheme;
        if(chosen!==currentScheme){currentScheme=chosen;restart();}
        if(epoch!==resetToken.current){epoch=resetToken.current;restart();}
        if(!controls.current.playing){last=now;}
        else if(now-last>=50){
          last=now-last>100?now:last+50;
          if(ending){
            if(now>=resetAt){physics.reset(Math.floor(Math.random()*physics.resets.length));restart();}
          } else {
            const observed=physics.observation();
            scheduler.advance(physics.steps);
            if(scheduler.needsRequest(physics.steps))request(observed);
            previous=observed;
            let command=scheduler.action(physics.steps);
            if(controls.current.monitor&&density){
              alarmTicks=score>1?alarmTicks+1:0;
              if(alarmTicks>=10&&!helper)helper=new ScriptedHelper(physics);
              if(helper)command=helper.action();else if(score>1)command=command.map(x=>x*.35);
            }else {alarmTicks=0;helper=undefined;}
            const filtered=filter.apply(command,controls.current.safety);separation=filtered;
            scene.safetyColor(filtered.distance);
            physics.step(filtered.command);
            if(controls.current.safety==="Path")replanner.observe(command,filtered.command,scheduler,physics.steps);
            else replanner.stoppedSteps=0;
            const done=physics.success(),failed=!done&&physics.steps>=(actualTask==="push"?300:240);
            if(done||failed){ending=true;resetAt=now+1800;generation++;doneCount+=Number(done);failedCount+=Number(failed);}
            status=done?"Done":failed?"Failed":controls.current.safety!=="Off"&&(!separation.feasible||separation.scale<.02)?"Stopped for person":
              separation.emergency?"Emergency separation":controls.current.safety!=="Off"&&separation.scale<.99?"Slowing for person":helper?"Asking for help":controls.current.monitor&&score>1?"Unsure":"Working";
          }
        }
        rates.sample(now,physics.steps,scene.frames,controls.current.playing&&!ending);
        const canvas=scene.renderer.domElement;
        canvas.dataset.status=status;canvas.dataset.visible=String(!document.hidden);
        canvas.dataset.controlRate=String(rates.rate);canvas.dataset.frameRate=String(rates.frames);
        if(now-readAt>=250){
          readAt=now;
          const overlay=scene.tipScreen(),human=scene.humanScreen(),progress=taskProgress(physics);
          setReadout({status,seconds:physics.steps*.05,latency:primaryLatency,backend:model.backend,done:doneCount,failed:failedCount,
            rate:rates.rate,frames:rates.frames,score,calibrated:!!density,distance:separation.distance,speedScale:separation.scale,speed:separation.speed,
            feasible:separation.feasible,overlayX:overlay.x,overlayY:overlay.y,humanX:human.x,humanY:human.y,humanVisible:human.visible,
            progress:progress.text,progressDetail:progress.detail,success:progress.done,visible:true,slow:rates.slow});
        }
        frame=requestAnimationFrame(tick);
      }
      visibilityChanged=()=>{
        const now=performance.now();cancelAnimationFrame(frame);
        rates.visibility(!document.hidden,now,physics.steps,scene.frames);
        if(document.hidden){hiddenAt=now;setReadout(value=>({...value,visible:false,slow:false,rate:0,frames:0}));}
        else{
          if(hiddenAt&&ending)resetAt+=now-hiddenAt;
          hiddenAt=0;last=now;readAt=now-250;
          setReadout(value=>({...value,visible:true,slow:false,rate:0,frames:0}));
          frame=requestAnimationFrame(tick);
        }
      };
      document.addEventListener("visibilitychange",visibilityChanged);
      if(!document.hidden)frame=requestAnimationFrame(tick);else hiddenAt=performance.now();
    }
    void start().catch(()=>{if(!disposed)setError("The workspace could not start. Check your connection and try again.");});
    return()=>{
      disposed=true;cancelAnimationFrame(frame);document.removeEventListener("visibilitychange",visibilityChanged);
      if(runtime.current===active)runtime.current=undefined;
      if(active){active.scene.dispose();active.physics.dispose();const released=active;
        void Promise.allSettled([...pending]).then(async()=>{await released.policy?.dispose();await released.rtc?.dispose();await released.density?.dispose();});}
    };
  },[task,policy,attempt]);

  function reset(random=false){const physics=runtime.current?.physics;if(!physics)return;

    physics.reset(random?Math.floor(Math.random()*physics.resets.length):0);resetToken.current++;setReadout(x=>({...x,status:"Working",seconds:0}));}

  return <>

    <div className="page-intro"><div><p className="eyebrow">LEARNED MANIPULATION</p><h1>{experiment?.title??"A skill you can interrupt."}</h1></div>

    <p>{experiment?experiment.prompt:<>A frozen policy controls this simulated arm on your device. {task==="insert"?"Drag the hole fixture to move the goal":"Drag the blue T to change the task"}, push the arm with Shift + drag, or move the person.</>} <a href="?view=how">About: what to try and how to read it</a></p></div>

    <WorkspaceStarts active={experiment}/>

    <div className="workspace">

      <section className="viewport" aria-label="Live robot simulation">

        <div ref={host} className="scene-host"/>

        <div className="scene-label"><span className="live-mark"/> LIVE PHYSICS <span className="scene-subtitle">Panda · {task==="insert"?"Peg insertion":"Push T"}</span></div>
        {!loading&&!error&&<>
          <div className={`scene-status ${readout.status.toLowerCase().split(" ")[0]}`} aria-hidden="true"><span>{statusIcons[playing?readout.status:"Paused"]??"…"}</span>{playing?readout.status:"Paused"}</div>
          <div className={`task-progress${readout.success?" done":""}`} aria-label="Task progress"><span>{readout.progress}</span><small>{readout.progressDetail}</small></div>
          {!humanInteracted&&readout.humanVisible&&<div className="human-label" style={{left:readout.humanX,top:readout.humanY}}>Person's arm, drag it <span aria-hidden="true">↗</span></div>}
          {guideOpen&&task!=="insert"&&<aside className="scene-guide" aria-label="First visit guide">
            <ol><li>Watch the arm push the T onto the green target.</li><li>Drag the T somewhere else.</li><li>Drag the person's arm into its way. Open Safety filter and choose Barrier.</li></ol>
            <button onClick={()=>{dismissGuide(browserStorage());setGuideOpen(false);}}>Got it</button>
          </aside>}
        </>}

        {(loading||error)&&<div className="workspace-loading" role="status">{error?<><p>{error}</p><button onClick={()=>setAttempt(value=>value+1)}>Retry workspace</button><button onClick={()=>location.reload()}>Reload page</button></>:<><div className="loading-symbol"/>{loading}</>}</div>}

        <div className="scene-tools"><button onClick={()=>runtime.current?.scene.resetView()}>Reset view</button><button onClick={()=>runtime.current?.scene.resetView(true)}>Top view</button></div>

        <div className="scene-caption">Drag an object to change the task. Drag the background to orbit.</div>

        {!loading&&!error&&((doubt&&canShowDoubt(policy,readout.calibrated))||bubble)&&<div className="scene-readouts">
          {doubt&&canShowDoubt(policy,readout.calibrated)&&<div className="doubt-readout"><span>Doubt</span><meter min="0" max="1" value={Math.min(1,readout.score)} aria-label="Failure monitor score"/><small>{readout.score>1?"Above threshold":"Below threshold"}</small></div>}
          {bubble&&<div className={readout.distance<.04?"distance-readout violation":"distance-readout"}>
            <span>{Number.isFinite(readout.distance)?`${(readout.distance*100).toFixed(1)} cm separation`:"Measuring separation"}</span>
            <small>{safety==="Off"?"Safety filter off":readout.feasible?`Command ${(readout.speedScale*100).toFixed(0)}% (${(readout.speed*100).toFixed(1)} cm/s)`:"No feasible safe command"}</small>
            {readout.distance<.04&&<strong>Protected distance crossed</strong>}
          </div>}
        </div>}

      </section>

      <aside className="control-panel" aria-label="Simulation controls">

        <div className="control-actions">
        <div className="panel-heading"><h2>Try it yourself</h2><button className="play-control" disabled={!!loading||!!error} onClick={()=>setPlaying(!playing)} aria-label={playing?"Pause simulation":"Play simulation"}>{playing?"Pause":"Play"}</button></div>
        <div className="reset-row"><button onClick={()=>reset()} title="Restore the standard pose without changing your settings">Reset episode</button><button onClick={()=>reset(true)} title="Try another pose with the same settings">Random start</button></div>
        </div>

        <label htmlFor="task">Task</label><select id="task" value={task} onChange={e=>{const v=e.target.value;setTask(v);setPolicy(v==="push"?"act":"flow");if(v==="push"&&scheme==="rtc")setScheme("wait");if(v==="shared")setSafety("Barrier");}}><option value="push">Push the T</option><option value="insert">Insert the peg</option><option value="shared">Shared space</option></select>

        <label htmlFor="policy">Policy</label><select id="policy" aria-describedby="policy-help" value={policy} onChange={e=>{setPolicy(e.target.value);if(!["flow","flow-long","flow-noisy"].includes(e.target.value)&&scheme==="rtc")setScheme("wait");}}>

          {[["bc","Baseline"],["act","ACT"],["flow","Flow"],["flow-long","Flow (long chunks)"],["flow-noisy","Flow (noisy data)"],["student","One-step"],["practiced","Practiced"]].filter(([id])=>!["flow-long","flow-noisy"].includes(id)||available[id]).map(([id,name])=><option key={id} value={id} disabled={!available[id]}>{name}{!available[id]?" (unavailable)":""}</option>)}

        </select>

        <p id="policy-help" className="control-help">{({bc:"Baseline predicts one command at a time.",act:"ACT predicts a chunk of future actions from demonstrations.",flow:"Flow generates action chunks from sampled noise.","flow-long":"Flow predicts longer chunks to keep more commands queued.","flow-noisy":"Flow learned from recovery demonstrations collected with perturbed expert commands.",student:"One-step generates a chunk in one network call, learned from Flow.",practiced:"Practiced uses the checkpoint selected after offline practice."} as Record<string,string>)[policy]} <a href="?view=how#policies">Policy guide</a> · <a href="?view=how#controls">Controls explained</a></p>

        <ControlGroup id="timing-options" label="Timing" value={`${delay} ms · ${{wait:"Wait",switch:"Switch",rtc:"Real-time",ensemble:"Ensemble"}[scheme]}`} reveal={delay>0||scheme!=="wait"}>
        <div className="range-heading"><label htmlFor="delay">Inference delay</label><output htmlFor="delay">{delay} ms</output></div>

        <input id="delay" aria-describedby="delay-help" type="range" min="0" max="300" step="25" value={delay} onChange={e=>setDelay(Number(e.target.value))}/>
        <p id="delay-help" className="control-help">Extra wait added to each policy call. Compare execution modes at the same delay.</p>

        <label htmlFor="scheme">Execution</label><select id="scheme" aria-describedby="execution-help" value={scheme} onChange={e=>setScheme(e.target.value as ExecutionScheme)}><option value="wait">Wait</option><option value="switch">Switch</option><option value="rtc" disabled={!["flow","flow-long","flow-noisy"].includes(policy)}>Real-time chunking{!["flow","flow-long","flow-noisy"].includes(policy)?" (requires Flow)":""}</option></select>
        <p id="execution-help" className="control-help">{scheme==="wait"?"Holds position while a new chunk is generated.":scheme==="switch"?"Uses queued commands, then switches to the new time-aligned chunk.":"Uses queued commands and conditions the new chunk on that motion."}</p>

        </ControlGroup>

        <ControlGroup id="safety-options" label="Safety filter" value={safety==="Path"?"Along path":safety} reveal={safety!=="Off"}>

        <label htmlFor="safety">Safety filter</label><select id="safety" aria-describedby="safety-help" value={safety} onChange={e=>setSafety(e.target.value as SafetyMode)}><option>Off</option><option>Classic</option><option>Barrier</option><option value="Path">Along path</option></select>
        <p id="safety-help" className="control-help">{({Off:"Commands are unfiltered. The bubble alone does not enable protection.",Classic:"Slows the command as separation decreases.",Barrier:"Adjusts command speed and direction for separation.",Path:"Brakes along the requested direction; can redirect in an emergency."} as Record<string,string>)[safety]}</p>

        </ControlGroup>

        <ControlGroup id="monitor-options" label="Failure monitor" value={policy!=="flow"?"Requires Flow":monitor?"On":"Off"} reveal={policy==="flow"&&monitor}>
        <label className="check"><input type="checkbox" checked={policy==="flow"&&monitor} onChange={e=>setMonitor(e.target.checked)} disabled={policy!=="flow"}/>Failure monitor</label>
        {policy==="flow"&&<p className="control-help">A sustained alarm slows the arm, then a scripted helper takes over. The doubt gauge can stay visible with this intervention off.</p>}

        {policy!=="flow"&&<p className="feature-note">Doubt and the failure monitor need standard Flow.{!["flow-long","flow-noisy"].includes(policy)&&" Real-time chunking needs a Flow policy."}<br/><button onClick={()=>{setDoubt(true);setPolicy("flow");}}>Show doubt (switch to Flow)</button></p>}

        </ControlGroup>

        <details className="overlay-options"><summary>Show on the scene</summary>

          <label className="check"><input type="checkbox" checked={paths} onChange={e=>setPaths(e.target.checked)}/>Possible next moves</label>

          <label className="check"><input type="checkbox" checked={policy==="flow"&&doubt} onChange={e=>setDoubt(e.target.checked)} disabled={policy!=="flow"}/>Doubt gauge</label>

          <label className="check"><input type="checkbox" checked={bubble} onChange={e=>setBubble(e.target.checked)}/>Safety bubble</label>

        </details>


        <p className="runtime-note">{error?"Workspace unavailable":readout.backend?<>{readout.latency>0?<>Policy runs in <strong>{readout.latency.toFixed(1)} ms</strong></>:"Waiting for the first policy call"}<br/>{readout.backend==="WASM"?"Running on the CPU in your browser":"Running with WebGPU"}<br/>{readout.visible?<>Control rate {readout.rate.toFixed(1)} Hz · {readout.frames.toFixed(0)} frames/s</>:"Paused while this page is hidden"}</>:"Loading policy timing"}</p>

      </aside>

      <div className="status-bar"><span role="status" aria-live="polite" aria-atomic="true" className={`status ${readout.status.toLowerCase()}`}>{error?"Workspace unavailable":loading?loading:playing?readout.status:"Paused"}</span><span>{readout.seconds.toFixed(1)} s in episode</span>{playing&&readout.visible&&readout.slow&&<span>Running slower than real time on this device</span>}<span>Episodes this visit: {readout.done} done, {readout.failed} failed</span></div>

    </div>

    <p className="live-context">Live exploration uses a fixed model. Your interactions do not retrain it, and this visit's episode counts do not change the measured results.</p>
    <details className="details live-experiments"><summary>Guided experiments: change a setting and know what to watch</summary><Experiments/></details>
    <details className="details"><summary>Details</summary>{available[policy]&&<p>Loaded model: <code>{available[policy].file}</code> · {(available[policy].bytes/1e6).toFixed(2)} MB. State input contains tool, object and goal poses, joint position and velocity, and the preceding command. The policy receives the current and preceding observations. {policy==="bc"?"Baseline predicts one command, held across the next control ticks.":`Each prediction covers ${available[policy].horizon} control actions.`}</p>}{policy==="flow-noisy"&&available[policy]&&<p>This Flow model learned from {available[policy].demonstrations} demonstrations collected while noise perturbed the expert's commands. Its labels remain the expert's clean corrections at those visited states. The selected command-noise standard deviation is {available[policy].noise_std} in normalized action units. No command noise is added here. ACT remains the initial Push policy because the paired evaluation does not clearly favor this model over ACT. <a href="?view=robustness">Compare the frozen robustness results</a>.</p>}{policy==="practiced"&&available[policy]&&<p>Practice used {available[policy].practice_budget} episodes per training seed. {available[policy].practice_method==="Noise-space SAC"?"The actor chooses input noise for a frozen Flow generator. ":""} Validation selected the checkpoint at {available[policy].practice_episodes} episodes{available[policy].practice_episodes===0?", which is the base policy":""}.</p>}<p>MuJoCo steps the same physical model used for training. ONNX Runtime runs the learned policy locally. Proposed paths show tip commands before contact. Noise-conditioned policies show alternative samples; deterministic policies show one path. The monitor compares feature novelty and action spread with thresholds from successful runs. A sustained alarm slows the arm, then a scripted helper takes over for the rest of the episode. Calibration applies to ordinary Flow execution; delayed or modified execution can change its false-alarm rate.</p><p>The safety filter measures every robot-link capsule against the human capsules. Barrier solves a constrained projection each control step. Classic scales down speed with distance. Along path brakes in the requested direction and replans after a sustained stop. Its emergency filter may change direction at very close distance. Dragged hands move at the assumed speed bound. An infeasible constraint commands a stop and is shown explicitly. The prediction assumes bounded tracking error, which a forceful push on the arm can exceed. This is a simulation study, not a certified safety function.</p><p>Focus the scene and use the arrow keys to move the object. Hold Control with the arrow keys to move the hand. Hold Shift with the arrow keys to push the arm. Image-input policies are shown as recorded rollouts on the Learning page.</p><a href="?view=speed">Explore policy speed</a></details>

  </>;

}


export function Live(props:{task:string;setTask:(x:string)=>void;policy:string;setPolicy:(x:string)=>void}) {
 const [phone,setPhone]=useState(matchMedia("(max-width:700px)").matches);
 const [recorded,setRecorded]=useState(false);
 const [models,setModels]=useState<Record<string,Record<string,ModelInfo>>>({}),[modelError,setModelError]=useState(false),[attempt,setAttempt]=useState(0);
 useEffect(()=>{let active=true;setModelError(false);void fetch(`${import.meta.env.BASE_URL}models/available.json`).then(r=>{if(!r.ok)throw Error();return r.json();}).then(data=>{if(active)setModels(data);}).catch(()=>{if(active)setModelError(true);});return()=>{active=false;};},[attempt]);
 useEffect(()=>{const media=matchMedia("(max-width:700px)");const changed=()=>setPhone(media.matches);media.addEventListener("change",changed);return()=>media.removeEventListener("change",changed);},[]);
 const task=props.task==="insert"?"insert":"push";
 if(phone||recorded)return <section className="mobile-video"><p className="eyebrow">RECORDED MANIPULATION</p><h1>A learned skill, in motion.</h1><p>This recorded {task==="insert"?"insertion":"pushing"} episode uses the trained Flow policy. It does not respond to live controls.</p>{props.policy==="flow-noisy"&&<p>This recording shows original Flow. Use a laptop to try Flow trained with noisy demonstrations, or <a href="?view=robustness">compare its measured results</a>.</p>}{props.task==="shared"&&<p>The shared workspace needs the live laptop view. This recording shows pushing without a person.</p>}<label className="picker">Recorded task<select value={task} onChange={event=>props.setTask(event.target.value)}><option value="push">Push the T</option><option value="insert">Insert the peg</option></select></label><video key={task} src={`${import.meta.env.BASE_URL}media/${task}-flow-50.mp4`} poster={`${import.meta.env.BASE_URL}media/${task}-flow-50.png`} controls muted playsInline loop preload="metadata" aria-label="Recorded learned manipulation"/><p className="phone-note">{phone?"Open on a laptop to interact.":"Use the video controls to play this recorded episode."}</p><p>Explore the charts to compare learning, speed, and behavior around people. <a href="?view=how">Read the guide to the project and its results.</a></p>{!phone&&<button onClick={()=>setRecorded(false)}>Return to the live workspace</button>}</section>;
 const available=models[task]??{};
 const requested=["bc","act","flow","flow-long","flow-noisy","student","practiced"].includes(props.policy)?props.policy:"flow";
 const policy=Object.keys(available).length&&!available[requested]?"flow":requested;
 return <>{modelError&&<div className="load-notice" role="status"><p>The policy list could not load.</p><button onClick={()=>setAttempt(value=>value+1)}>Retry policy list</button></div>}<LiveDesktop {...props} policy={policy} available={available}/><p className="video-fallback">If this device cannot keep up, <button onClick={()=>setRecorded(true)}>watch a recorded rollout</button>.</p></>;
}
