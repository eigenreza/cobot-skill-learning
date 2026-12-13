const choices:Record<string,readonly string[]>={
  view:["live","learning","speed","doubt","safety","robustness","how","reproduce"],
  task:["push","insert","shared"],policy:["bc","act","flow","flow-long","flow-noisy","student","practiced"],
  measure:["success","jerk"],speed:["solver","delay","hardware"],filter:["none","classic","barrier","path"],
  execution:["wait","switch","rtc"],safety:["Off","Classic","Barrier","Path"],demonstrations:["50","200"],
  experiment:["recovery","delay","separation","alarm"]
};
export function normalizeQuery(search:string){
  const query=new URLSearchParams(search);
  for(const [key,values] of Object.entries(choices))if(query.has(key)&&!values.includes(query.get(key)!))query.delete(key);
  for(const key of ["play","monitor","paths","bubble","doubt"])if(query.has(key)&&!["0","1"].includes(query.get(key)!))query.delete(key);
  if(query.has("delay")){const value=Number(query.get("delay"));query.set("delay",String(Number.isFinite(value)?Math.round(Math.max(0,Math.min(300,value))/25)*25:0));}
  const task=query.get("task")??"push",policy=query.get("policy")??(task==="push"?"act":"flow");
  if(query.get("execution")==="rtc"&&!["flow","flow-long","flow-noisy"].includes(policy))query.set("execution","wait");
  return query;
}
export function currentRoute(){const query=normalizeQuery(location.search),task=query.get("task")??"push";return {view:query.get("view")??"live",task,policy:query.get("policy")??(task==="push"?"act":"flow")};}
export function replaceQuery(query:URLSearchParams){window.history.replaceState(null,"",`${location.pathname}${query.size?"?"+query:""}${location.hash}`);}
