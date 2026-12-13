import puppeteer from "puppeteer-core";
import {writeFile} from "node:fs/promises";
const browser=await puppeteer.launch({executablePath:process.env.CHROME_PATH,headless:true,args:["--enable-unsafe-swiftshader"]});
const address=process.env.SITE_URL??"http://localhost:4173/cobot-skill-learning/";
const report={checks:[],errors:[]};
const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms));
const check=(name,condition)=>{if(!condition)throw Error(name);report.checks.push(name);};
try{
 const page=await browser.newPage();await page.setViewport({width:1366,height:768});
 page.on("pageerror",e=>report.errors.push(String(e)));
 const state=()=>page.$eval("canvas",node=>({...node.dataset}));
 const button=async text=>{const buttons=await page.$$("button");for(const button of buttons)if(await button.evaluate(node=>node.textContent)===text){await button.click();return;}throw Error("Button missing: "+text);};
 await page.goto(address+"?task=push&policy=act&backend=wasm&play=0",{waitUntil:"domcontentloaded"});
 await page.waitForSelector("canvas[data-policy]",{timeout:60000});await page.waitForFunction(()=>!document.querySelector(".workspace-loading"),{timeout:60000});await pause(350);
 check("Push keeps ACT as its default",await page.$eval("#policy",node=>node.value)==="act");
 check("ACT has no on-scene doubt element",await page.$(".viewport .doubt-readout")===null);
 check("Unavailable features are explained in the panel",(await page.$eval(".feature-note",node=>node.textContent)).includes("Doubt and the failure monitor need standard Flow."));
 check("First visit shows three guide steps",(await page.$$(".scene-guide li")).length===3);
 await page.focus(".scene-guide button");await page.keyboard.press("Enter");
 check("Guide dismisses by keyboard",await page.$(".scene-guide")===null);
 await page.reload({waitUntil:"domcontentloaded"});await page.waitForSelector("canvas[data-policy]",{timeout:60000});await page.waitForFunction(()=>!document.querySelector(".workspace-loading"),{timeout:60000});await pause(350);
 check("Guide remains dismissed on reload",await page.$(".scene-guide")===null);
 const push=await state();
 const object=push.object.split(",").map(Number),goal=push.goal.split(",").map(Number);
 const expected=`Block ${(Math.hypot(object[0]-goal[0],object[1]-goal[1])*100).toFixed(1)} cm and ${(Math.abs(Number(push.yaw))*180/Math.PI).toFixed(0)}° from target`;
 check("Progress matches the current physical state",(await page.$eval(".task-progress",node=>node.textContent)).includes(expected));
 await button("Top view");await pause(100);const top=await state();check("Top view changes framing",top.view==="top"&&top.camera!==push.camera);
 await button("Reset view");await pause(100);check("Reset view restores the task frame",(await state()).camera===push.camera);
 await page.select("#task","insert");await page.waitForFunction(()=>document.querySelector("canvas")?.dataset.task==="insert",{timeout:60000});await pause(350);
 check("Task change reframes the workspace",(await state()).camera!==push.camera);
 check("Insert progress describes the hole",(await page.$eval(".task-progress",node=>node.textContent)).includes("from the hole"));
 await page.select("#task","push");await page.waitForFunction(()=>document.querySelector("canvas")?.dataset.policy==="act",{timeout:60000});await pause(350);
 if(!await page.$eval("#monitor-options",node=>node.open))await page.click("#monitor-options>summary");
 await button("Show doubt (switch to Flow)");await page.waitForSelector(".viewport .doubt-readout",{timeout:60000});
 check("One-click doubt loads Flow",await page.$eval("#policy",node=>node.value)==="flow");
 // A real tab switch must stop both simulation and rendering, without catch-up.
 await page.click('[aria-label="Play simulation"]');await page.waitForFunction(()=>Number(document.querySelector("canvas")?.dataset.steps)>10,{timeout:30000});
 const other=await browser.newPage();await other.goto("about:blank");await other.bringToFront();await pause(300);
 check("Browser reports the task tab hidden",await page.evaluate(()=>document.hidden));
 const hidden=await state();await pause(2200);const held=await state();
 check("Hidden physics is paused",held.steps===hidden.steps);check("Hidden rendering is paused",held.frames===hidden.frames);
 check("Hidden page clears slow-device warning",!(await page.$eval(".status-bar",node=>node.textContent)).includes("Running slower"));
 await page.evaluate(()=>{
  window.resumeSample=null;
  const visible=()=>{
   if(document.hidden)return;document.removeEventListener("visibilitychange",visible);
   const canvas=document.querySelector("canvas"),started=performance.now(),steps=Number(canvas.dataset.steps);
   const observer=new MutationObserver(()=>{const delta=Number(canvas.dataset.steps)-steps;if(delta>0){window.resumeSample={steps:delta,milliseconds:performance.now()-started};observer.disconnect();}});
   observer.observe(canvas,{attributes:true,attributeFilter:["data-steps"]});
  };
  document.addEventListener("visibilitychange",visible);
 });
 await page.bringToFront();await page.waitForFunction(()=>window.resumeSample,{timeout:5000});
 const resumed=await page.evaluate(()=>{const value=window.resumeSample;delete window.resumeSample;return value;});report.resume=resumed;
 check("Visible page resumes without time catch-up",resumed.steps>0&&resumed.steps<=Math.ceil(resumed.milliseconds/50)+1);
 check("Visible return starts fresh slow-device sampling",!(await page.$eval(".status-bar",node=>node.textContent)).includes("Running slower"));
 await other.close();
 // Storage can be denied without preventing dismissal during this visit.
 const blocked=await browser.newPage();await blocked.setViewport({width:1366,height:768});
 await blocked.evaluateOnNewDocument(()=>Object.defineProperty(window,"localStorage",{get(){throw new DOMException("Unavailable","SecurityError");}}));
 await blocked.goto(address+"?task=push&policy=act&backend=wasm&play=0",{waitUntil:"domcontentloaded"});await blocked.waitForSelector(".scene-guide button",{timeout:60000});await blocked.click(".scene-guide button");
 check("Guide dismisses with storage unavailable",await blocked.$(".scene-guide")===null);await blocked.close();
 check("No new script errors",report.errors.length===0);
}catch(error){report.failure=String(error);process.exitCode=1;}
finally{await browser.close();await writeFile("../runs/legibility-check.json",JSON.stringify(report,null,2)+"\n");console.log(JSON.stringify(report,null,2));}
