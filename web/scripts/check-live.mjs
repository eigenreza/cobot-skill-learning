import puppeteer from "puppeteer-core";
import {readFile,writeFile} from "node:fs/promises";
import {createRequire} from "node:module";
const require=createRequire(import.meta.url);
const address=process.env.SITE_URL??"http://localhost:4173/cobot-skill-learning/";
const reportPath=process.env.WEB_REPORT??"../runs/web-check.json";
const browser=await puppeteer.launch({executablePath:process.env.CHROME_PATH,headless:true,
  args:["--disable-background-timer-throttling","--disable-renderer-backgrounding","--disable-backgrounding-occluded-windows","--enable-unsafe-swiftshader"]});
const report={browser:await browser.version(),pages:[],errors:[]};
try{
  const page=await browser.newPage();
  await page.setViewport({width:1440,height:1000,deviceScaleFactor:1});
  page.on("response",response=>{if(response.status()>=400)report.errors.push(String(response.status())+" "+new URL(response.url()).pathname);});
  page.on("pageerror",error=>report.errors.push(String(error)));
  page.on("console",entry=>{if(entry.type()==="error")report.errors.push(entry.text());});
  const started=performance.now();
  await page.goto(address+"?backend=wasm",{waitUntil:"domcontentloaded"});
  await page.waitForSelector("canvas[data-tip]",{timeout:60000});
  report.sceneMilliseconds=performance.now()-started;
  report.sceneBudgetMilliseconds=5000;
  if(report.sceneMilliseconds>report.sceneBudgetMilliseconds)throw new Error("The interactive scene exceeded its startup budget.");
  await page.waitForSelector("canvas[data-policy]",{timeout:60000});
  await page.waitForFunction(()=>!document.querySelector(".workspace-loading"));
  report.policyReadyMilliseconds=await page.evaluate(()=>performance.getEntriesByName("policy-ready")[0].startTime);
  if(report.policyReadyMilliseconds>report.sceneBudgetMilliseconds)throw new Error("The ready workspace exceeded its startup budget.");
  const original=await page.$eval("canvas",node=>node.dataset.tip);
  await page.waitForFunction(()=>Number(document.querySelector("canvas")?.dataset.steps)>40,{timeout:60000});
  const changed=await page.$eval("canvas",node=>node.dataset.tip);
  if(original===changed)throw new Error("The arm did not move.");
  report.live=await page.evaluate(()=>({tip:document.querySelector("canvas").dataset.tip,
    readout:document.querySelector(".runtime-note").innerText,status:document.querySelector(".status-bar").innerText,
    marks:performance.getEntriesByType("mark").map(item=>({name:item.name,milliseconds:item.startTime}))}));
  await page.addScriptTag({content:await readFile(require.resolve("axe-core/axe.min.js"),"utf8")});
  const checks=process.argv.includes("--quick")?["live"]:["live","learning","speed","doubt","safety","robustness","how","reproduce"];
  for(const view of checks){
    if(view!=="live"){
      await page.goto(address+"?view="+view,{waitUntil:"networkidle0"});
      await page.addScriptTag({content:await readFile(require.resolve("axe-core/axe.min.js"),"utf8")});
    }
    const result=await page.evaluate(async()=>{
      const audit=await window.axe.run(document,{runOnly:{type:"tag",values:["wcag2a","wcag2aa","wcag21aa"]}});
      return audit.violations.filter(item=>["serious","critical"].includes(item.impact)).map(item=>({id:item.id,impact:item.impact,nodes:item.nodes.map(node=>node.target)}));
    });
    report.pages.push({view,violations:result});
  }
  await page.screenshot({path:process.env.WEB_SCREENSHOT??"../runs/live-check.png",fullPage:true});
  if(report.pages.some(item=>item.violations.length)||report.errors.length)throw new Error("Browser checks found errors.");
} catch(error){report.failure=String(error);process.exitCode=1;}
finally{await writeFile(reportPath,JSON.stringify(report,null,2)+"\n");await browser.close();console.log(JSON.stringify(report,null,2));}
