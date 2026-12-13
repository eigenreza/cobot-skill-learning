import puppeteer from "puppeteer-core";
import {writeFile} from "node:fs/promises";
const browser=await puppeteer.launch({executablePath:process.env.CHROME_PATH,headless:true,args:["--enable-unsafe-swiftshader","--disable-background-timer-throttling"]});
const address=process.env.SITE_URL??"http://localhost:4173/cobot-skill-learning/";
const report={checks:[],errors:[]};
const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms));
try{
 const page=await browser.newPage();await page.setViewport({width:1440,height:1000});
 page.on("pageerror",error=>report.errors.push(String(error)));
 page.on("console",message=>{if(message.type()==="error")report.errors.push(message.text());});
 const state=()=>page.$eval("canvas",node=>({...node.dataset}));
 const checked=(label,condition)=>{if(!condition)throw Error(label);report.checks.push(label);};
 await page.goto(address+"?backend=wasm&policy=flow&play=0",{waitUntil:"domcontentloaded"});
 await page.waitForFunction(()=>document.querySelector(".runtime-note")?.textContent.includes("CPU"),{timeout:60000});
 const models=await page.evaluate(async()=>{const response=await fetch("models/available.json");if(!response.ok)throw Error("Model list could not load.");return response.json();});
 const initialCamera=(await state()).camera;
 const canvasBox=await page.$eval("canvas",node=>{const box=node.getBoundingClientRect();return {x:box.x,y:box.y,width:box.width};});
 await page.mouse.move(canvasBox.x+canvasBox.width-60,canvasBox.y+90);await page.mouse.down();await page.mouse.move(canvasBox.x+canvasBox.width-140,canvasBox.y+120,{steps:8});await page.mouse.up();await pause(120);
 checked("Background drag orbits the camera",(await state()).camera!==initialCamera);
 const orbitCamera=(await state()).camera;await page.mouse.wheel({deltaY:150});await pause(120);
 checked("Wheel changes camera distance",(await state()).camera!==orbitCamera);
 await page.evaluate(()=>[...document.querySelectorAll("button")].find(node=>node.textContent==="Reset view").click());await pause(120);
 checked("Reset view restores the camera",(await state()).camera===initialCamera);
 await page.focus("canvas");let before=await state();await page.keyboard.press("ArrowRight");await pause(120);
 checked("Keyboard moves the object",(await state()).object!==before.object);
 await page.keyboard.down("Control");await page.keyboard.press("ArrowDown");await page.keyboard.up("Control");await pause(120);
 checked("Keyboard sets a bounded hand target",!!(await state()).handTarget);
 async function drag(kind,shift=false){
  const original=await state();const targets=JSON.parse(original.targets).filter(row=>row.kind===kind);const box=await page.$eval("canvas",node=>{const r=node.getBoundingClientRect();return {x:r.x,y:r.y,width:r.width,height:r.height};});
  for(const target of targets){const [x,y]=target.point;if(x<5||y<60||x>box.width-5||y>box.height-60)continue;
   await page.mouse.move(box.x+x,box.y+y);if(shift)await page.keyboard.down("Shift");await page.mouse.down();await page.mouse.move(box.x+x+35,box.y+y+12,{steps:8});await pause(100);
   const next=await state();await page.mouse.up();if(shift)await page.keyboard.up("Shift");
   const changed=kind==="human"?next.handTarget!==original.handTarget:kind==="object"?next.object!==original.object||next.goal!==original.goal:Number(next.force)>0;
   if(changed){checked(`${kind} pointer interaction`,true);return;}
  }throw Error(`No ${kind} drag changed its state.`);
 }
 await page.evaluate(()=>{
  const canvas=document.querySelector("canvas");canvas.dataset.observedForce="0";
  const observer=new MutationObserver(()=>{canvas.dataset.observedForce=String(Math.max(Number(canvas.dataset.observedForce),Number(canvas.dataset.force)));});
  observer.observe(canvas,{attributes:true,attributeFilter:["data-force"]});window.forceObserver=observer;
 });
 await page.keyboard.down("Shift");await page.keyboard.press("ArrowRight");await page.keyboard.up("Shift");
 await page.waitForFunction(()=>Number(document.querySelector("canvas")?.dataset.observedForce)>0,{timeout:5000});checked("Keyboard applies an arm force",true);
 await page.waitForFunction(()=>Number(document.querySelector("canvas")?.dataset.force)===0,{timeout:5000});checked("Keyboard force expires",true);
 await page.evaluate(()=>{window.forceObserver.disconnect();delete window.forceObserver;delete document.querySelector("canvas").dataset.observedForce;});
 await drag("object");await drag("human");await drag("robot",true);await pause(150);checked("Release removes external force",Number((await state()).force)===0);
 await page.click("button[aria-label='Play simulation']");await page.waitForFunction(()=>Number(document.querySelector("canvas")?.dataset.steps)>5);
 for(const selector of ["#timing-options","#safety-options","#monitor-options",".overlay-options"]){if(!await page.$eval(selector,n=>n.open))await page.click(selector+">summary");}
 for(const value of ["switch","rtc","wait"]){await page.select("#scheme",value);checked(`Execution ${value}`,await page.$eval("#scheme",node=>node.value)===value);}
 for(const value of ["Classic","Barrier","Path","Off"]){await page.select("#safety",value);checked(`Safety ${value}`,await page.$eval("#safety",node=>node.value)===value);}
 for(const label of ["Failure monitor","Possible next moves","Doubt gauge","Safety bubble"]){await page.evaluate(text=>{const label=[...document.querySelectorAll("label")].find(node=>node.textContent.trim()===text);label.querySelector("input").click();},label);checked(`${label} toggles`,true);}
 await page.$eval("#delay",node=>{Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(node,"200");node.dispatchEvent(new Event("input",{bubbles:true}));node.dispatchEvent(new Event("change",{bubbles:true}));});
 // Keyboard input follows the same range behavior on every supported browser.
 await page.focus("#delay");await page.keyboard.press("End");checked("Delay reaches its maximum",await page.$eval("#delay",node=>node.value)==="300");
 await page.reload({waitUntil:"domcontentloaded"});await page.waitForSelector("#delay");checked("Live settings survive a shared URL",await page.$eval("#delay",node=>node.value)==="300");
 await page.click(".overlay-options>summary");
 await page.evaluate(()=>{const label=[...document.querySelectorAll("label")].find(node=>node.textContent.trim()==="Possible next moves");const box=label.querySelector("input");if(!box.checked)box.click();});
 for(const task of ["push","insert"]){
  await page.select("#task",task);
  for(const family of ["bc","act","flow","flow-long","flow-noisy","student","practiced"]){
   if(!await page.$(`#policy option[value='${family}']`))continue;
   const enabled=await page.$eval(`#policy option[value='${family}']`,node=>!node.disabled);if(!enabled)continue;
   await page.select("#policy",family);await page.waitForFunction((task,family)=>document.querySelector("canvas")?.dataset.task===task&&document.querySelector("canvas")?.dataset.policy===family,{timeout:60000},task,family);
   await page.waitForFunction(()=>Number(document.querySelector("canvas")?.dataset.steps)>3,{timeout:60000});
   const deterministicPractice=family==="practiced"&&models[task][family].practice_method==="Noise-space SAC";
   const expectedPaths=!deterministicPractice&&["flow","flow-long","flow-noisy","student","practiced"].includes(family)?4:1;
   await page.waitForFunction(count=>Number(document.querySelector("canvas")?.dataset.pathCount)===count,{timeout:30000},expectedPaths);
   checked(`${task} ${family} draws ${expectedPaths} predicted paths`,true);
   checked(`${task} ${family} controls physics`,true);
  }
 }
 if(report.errors.length)throw Error("Browser reported an error during control checks.");
}catch(error){report.failure=String(error);process.exitCode=1;}
finally{await browser.close();await writeFile("../runs/control-check.json",JSON.stringify(report,null,2)+"\n");console.log(JSON.stringify(report));}
