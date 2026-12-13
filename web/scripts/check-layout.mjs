import puppeteer from "puppeteer-core";
import {readFile,writeFile} from "node:fs/promises";
import {createRequire} from "node:module";
import {gzipSync} from "node:zlib";
import path from "node:path";
const require=createRequire(import.meta.url),address=process.env.SITE_URL??"http://localhost:4173/cobot-skill-learning/";
const browser=await puppeteer.launch({executablePath:process.env.CHROME_PATH,headless:true,args:["--enable-unsafe-swiftshader","--disable-background-timer-throttling","--disable-renderer-backgrounding"]});
const report={checks:[],errors:[]};
try{
 const page=await browser.newPage();page.on("pageerror",e=>report.errors.push(String(e)));
 const axe=await readFile(require.resolve("axe-core/axe.min.js"),"utf8");
 await page.setViewport({width:375,height:812,deviceScaleFactor:1});
 for(const view of ["live","learning","speed","doubt","safety","robustness","how","reproduce"]){
  await page.goto(address+`?view=${view}&backend=wasm`,{waitUntil:"networkidle0"});
  await page.addScriptTag({content:axe});
  const state=await page.evaluate(async()=>({overflow:document.documentElement.scrollWidth>innerWidth+1,canvas:!!document.querySelector("canvas"),video:!!document.querySelector("video"),violations:(await window.axe.run(document,{runOnly:{type:"tag",values:["wcag2a","wcag2aa","wcag21aa"]}})).violations.filter(x=>["serious","critical"].includes(x.impact)).map(x=>({id:x.id,nodes:x.nodes.map(n=>n.target)}))}));
  report.checks.push({view,width:375,...state});
  if(view==="live"||view==="learning")await page.screenshot({path:`../runs/phone-${view}.png`,fullPage:true});
  if(state.overflow||state.violations.length||(view==="live"&&(state.canvas||!state.video)))throw Error("Phone layout check failed: "+view);
 }
 await page.screenshot({path:"../runs/phone-check.png",fullPage:true});
 await page.setViewport({width:1440,height:1000,deviceScaleFactor:1});
 await page.emulateMediaFeatures([{name:"prefers-reduced-motion",value:"reduce"}]);
 await page.goto(address+"?backend=wasm",{waitUntil:"domcontentloaded"});
 await page.waitForSelector("canvas[data-policy][data-steps]",{timeout:60000});
 await page.waitForFunction(()=>!document.querySelector(".workspace-loading"),{timeout:60000});
 await new Promise(resolve=>setTimeout(resolve,1200));
 const paused=await page.$eval("canvas",node=>Number(node.dataset.steps)===0);
 if(!paused)throw Error("Reduced motion did not pause the simulation.");
 await page.keyboard.press("Tab");const skip=await page.evaluate(()=>document.activeElement.textContent);if(!skip.includes("Skip"))throw Error("Skip link is not first in keyboard order.");
 await page.focus('[aria-label="Play simulation"]');await page.keyboard.press("Enter");
 await page.waitForFunction(()=>Number(document.querySelector("canvas")?.dataset.steps)>10,{timeout:30000});
 await page.focus("#timing-options>summary");await page.keyboard.press("Enter");
 await page.focus("#delay");await page.keyboard.press("ArrowRight");const delay=await page.$eval("#delay",node=>Number(node.value));if(delay!==25)throw Error("Delay slider keyboard check failed.");
 await page.focus("canvas");await page.keyboard.press("ArrowRight");await page.keyboard.down("Control");await page.keyboard.press("ArrowLeft");await page.keyboard.up("Control");
 report.checks.push({view:"live",width:1440,reducedMotionPaused:paused,keyboardPlay:true,keyboardDelay:delay});
 const resources=await page.evaluate(()=>{const ready=performance.getEntriesByName("scene-ready")[0].startTime;return performance.getEntriesByType("resource").filter(r=>r.responseEnd<=ready).map(r=>new URL(r.name).pathname);});
 let bytes=0;const files=[];
 for(const resource of [...new Set(resources)]){const relative=resource.replace(new URL(address).pathname,"");if(relative.startsWith("/")||relative.includes(".."))continue;const filename=path.resolve("dist",relative);try{const size=gzipSync(await readFile(filename)).length;bytes+=size;files.push({file:relative,gzip_bytes:size});}catch{}}
 report.initialBundle={gzip_bytes:bytes,limit_bytes:5*1024*1024,files};if(bytes>report.initialBundle.limit_bytes)throw Error("Initial scene bundle exceeded its size budget.");
 await page.goto(address+"?view=learning",{waitUntil:"networkidle0"});await page.screenshot({path:"../runs/learning-check.png",fullPage:true});
 if(report.errors.length)throw Error("Browser script errors occurred.");
}catch(error){report.failure=String(error);process.exitCode=1;}
finally{await browser.close();await writeFile("../runs/layout-check.json",JSON.stringify(report,null,2)+"\n");console.log(JSON.stringify(report,null,2));}
