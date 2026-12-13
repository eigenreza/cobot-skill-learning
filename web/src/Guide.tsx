export const experiments = [
  {id:"recovery", label:"Move the T", prompt:"Press Play, then drag the blue T away from the green target. Watch how the arm responds.", title:"Interrupt a learned skill", settings:"Push · ACT · no safety filter", task:"push", policy:"act", safety:"Off", delay:0, execution:"wait", monitor:false, bubble:false,
    action:"Press Play, then drag the blue T away from the green target. Use Top view to compare their position and angle.",
    watch:"Watch whether the arm finds a new approach. Done means both position and angle meet the task rule. A large disturbance can still cause failure.", result:"learning", resultLabel:"Compare learning results"},
  {id:"delay", label:"Add delay", prompt:"Press Play. In Timing, compare Wait with Real-time chunking at the same delay. Reset the episode between trials.", title:"Make decisions arrive late", settings:"Insert · Flow (long chunks) · added delay", task:"insert", policy:"flow-long", safety:"Off", delay:200, execution:"rtc", monitor:false, bubble:false,
    action:"Press Play. Compare Wait, Switch and Real-time chunking at the same delay. Reset the episode after each change, then try zero delay.",
    watch:"Look for pauses or abrupt changes when a new chunk arrives. Real-time chunking conditions new commands on the queued motion. The live trial illustrates scheduling; the Speed page measures it.", result:"speed&speed=delay&task=insert", resultLabel:"Compare delay results"},
  {id:"separation", label:"Bring a person closer", prompt:"Press Play and drag the forearm toward the robot. Open Safety filter to compare how the arm slows or changes direction.", title:"Bring a person closer", settings:"Shared space · Flow · Barrier", task:"shared", policy:"flow", safety:"Barrier", delay:0, execution:"wait", monitor:false, bubble:true,
    action:"Press Play and watch the moving forearm. Drag it toward the robot, then compare Classic, Barrier and Along path. Off removes filtering.",
    watch:"Read separation, the status chip and task progress together. A stop can preserve distance yet prevent completion. Along path mainly brakes; Barrier can redirect motion. A person can approach a stopped arm.", result:"safety", resultLabel:"Compare safety results"},
  {id:"alarm", label:"Watch doubt", prompt:"Press Play, then drag the T away or push the robot with Shift + drag. Watch the doubt gauge and status.", title:"Inspect a failure alarm", settings:"Push · standard Flow · failure monitor", task:"push", policy:"flow", safety:"Off", delay:0, execution:"wait", monitor:true, bubble:false,
    action:"Press Play, then displace the T or push the arm with Shift + drag. Watch the doubt gauge and status. For a known alarm, open the recorded Doubt examples.",
    watch:"Above threshold means the calibrated score is elevated, not a probability of failure. A sustained alarm slows the arm, then a scripted helper takes over. An alarm is not guaranteed after a disturbance.", result:"doubt", resultLabel:"Inspect recorded alarms"}
] as const;

export function experimentUrl(item:typeof experiments[number]){
  return `?${new URLSearchParams({view:"live",experiment:item.id,task:item.task,policy:item.policy,safety:item.safety,delay:String(item.delay),execution:item.execution,monitor:item.monitor?"1":"0",paths:"1",bubble:item.bubble?"1":"0",doubt:item.monitor?"1":"0",play:"0"})}`;
}

export function WorkspaceStarts({active}:{active?:typeof experiments[number]}){
  return <section className="workspace-starts" aria-label="Workspace starting points">
    <nav aria-label="Choose an experiment"><span>Try an experiment</span>{experiments.map(item=><a key={item.id} href={experimentUrl(item)} aria-current={active?.id===item.id?"true":undefined} title="Open a fresh, paused workspace">{item.label}</a>)}<small>Each opens paused.</small></nav>
    {active&&<div className="experiment-prompt">
      <details><summary>What to watch</summary><p>{active.watch}</p><a href={`?view=${active.result}`}>{active.resultLabel}</a><a className="restart-example" href={experimentUrl(active)}>Reset this experiment</a></details>
    </div>}
  </section>;
}

export function Experiments(){return <section id="experiments" className="guide-section" aria-labelledby="experiments-heading">
  <h2 id="experiments-heading">Four things to try</h2>
  <p>Use the experiment links above the live workspace, or choose a starting point here. Each opens a fresh, paused workspace on a laptop. Press Play when ready. Change one setting at a time. On a phone, Live shows recordings; the result pages remain available.</p>
  <div className="experiment-grid">{experiments.map((item,index)=><section className="experiment" key={item.id}>
    <p className="experiment-number">0{index+1}</p><h3>{item.title}</h3><p className="experiment-settings">{item.settings}</p>
    <p><strong>Try:</strong> {item.action}</p><p><strong>Watch:</strong> {item.watch}</p>
    <div className="experiment-links"><a className="start-experiment" href={experimentUrl(item)}>Open {index+1}: {item.title.toLowerCase()}</a><a href={`?view=${item.result}`}>{item.resultLabel}</a></div>
  </section>)}</div>
  <p className="guide-note">Reset episode returns to the standard start; Random start chooses another pose. Flow samples noise, so repeating a start need not repeat its motion. The visit counter is exploratory, not an estimate of benchmark success. No interaction trains or updates a model.</p>
</section>;}

export function ControlReference(){return <section id="controls" className="guide-section" aria-labelledby="controls-heading">
  <h2 id="controls-heading">Controls and scene cues</h2>
  <p>Choose a task and policy in the side panel. Expand Timing, Safety filter or Failure monitor to change that behavior. Each heading shows its current setting, even while closed. Show on the scene contains the visual overlays.</p>
  <div className="guide-columns"><div><h3>Move things</h3><ul>
    <li><strong>Drag the object:</strong> move the blue T in Push, or the hole fixture in Insert. The peg stays attached to the gripper.</li>
    <li><strong>Drag the person's arm:</strong> move the human obstacle. Shared space also supplies a moving human path.</li>
    <li><strong>Shift + drag the robot:</strong> apply a temporary force.</li>
    <li><strong>Drag the background / scroll:</strong> orbit / zoom. Top view looks down on the table; Reset view restores the task camera.</li>
    <li><strong>Keyboard:</strong> focus the scene with Tab, then use arrow keys for the object, Control + arrows for the person, or Shift + arrows for a short force.</li>
  </ul></div><div><h3>Read the scene</h3><ul>
    <li><strong>Green target:</strong> the goal pose or highlighted hole. The progress text reports distance and orientation or depth.</li>
    <li><strong>Possible next moves:</strong> proposed tool commands before contact and safety edits. Multiple lines are alternative noise samples, not confidence bounds or guaranteed physical paths.</li>
    <li><strong>Doubt:</strong> a calibrated novelty and action-disagreement score for standard Flow. It can miss failures and raise false alarms.</li>
    <li><strong>Safety bubble:</strong> a distance cue around the person. Showing it does not turn on a filter. Separation uses all robot and human capsules, not only the tool tip.</li>
    <li><strong>Status:</strong> Done meets the task rule; Failed reaches the time limit. Asking for help means a scripted controller has taken over for the rest of that episode.</li>
  </ul></div></div>
  <details className="guide-disclosure"><summary>What the execution and safety settings change</summary>
    <dl className="guide-definitions"><dt>Inference delay</dt><dd>Extra time before a newly predicted chunk becomes available. It is added to actual inference time. This differs from the actuator delay tested on Robustness.</dd>
      <dt>Wait / Switch / Real-time chunking</dt><dd>Wait stops while generating each new chunk. Switch keeps executing the old chunk, then switches to the new time-aligned one. Real-time chunking also conditions generation on the queued prefix to make the transition consistent. A depleted queue still stops. Real-time chunking requires Flow.</dd>
      <dt>Off / Classic / Barrier / Along path</dt><dd>Off leaves commands unfiltered. Classic scales speed with distance. Barrier projects the command onto predicted separation constraints and may change direction. Along path scales the requested direction and replans after a sustained stop, with an emergency exception at very close distance.</dd>
      <dt>Failure monitor</dt><dd>Standard Flow only. The gauge can remain visible with intervention turned off. Calibration comes from ordinary Flow execution; added delay or other changes can alter the false-alarm rate.</dd>
      <dt>Separation / command speed</dt><dd>Separation is the minimum surface distance across the robot and human capsule pairs. The displayed speed is the filtered tool command, not measured motion. Its percentage is relative to the requested command; Barrier can exceed that request while redirecting or retreating.</dd>
      <dt>Policy timing / control rate / frames per second</dt><dd>Policy timing measures the primary model call, excluding the added delay and extra monitor samples. Control rate measures executed physics ticks; the target is 20 Hz. Frames per second measures drawing. These are distinct rates and depend on your device. Hidden pages pause; slow devices can take longer in wall-clock time than the episode clock.</dd>
    </dl>
  </details>
  <p>The filter's guarantee depends on valid initial separation, bounded human motion and tracking error, and feasible constraints. A forceful disturbance can break those assumptions. This simulation is not a certified safety function. <a href="?view=safety">Read the measured safety outcomes.</a></p>
</section>;}
