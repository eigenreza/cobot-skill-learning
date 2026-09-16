import puppeteer from "puppeteer-core";
import {readFile,writeFile} from "node:fs/promises";
import {createHash} from "node:crypto";
const hash=async path=>createHash("sha256").update(await readFile(path)).digest("hex");
const address=process.env.SITE_URL??"http://localhost:4173/cobot-skill-learning/";
const browser=await puppeteer.launch({executablePath:process.env.CHROME_PATH,headless:true,
  args:["--disable-background-timer-throttling","--disable-renderer-backgrounding","--enable-unsafe-swiftshader"]});
const report={browser:await browser.version(),hardware:"Intel Core i7-1165G7; NVIDIA GTX 1650 Ti Max-Q",load:process.env.TIMING_LOAD??"concurrent studies",measurements:[],unavailable:[]};
try{
  const page=await browser.newPage();await page.setViewport({width:1440,height:900});
  const models=process.argv.slice(2).length?process.argv.slice(2):["push-flow.onnx","push-flow-int8.onnx"];
  for(const backend of ["wasm","webgpu"]){
    for(const model of models){
      await page.goto(address+`measure.html?backend=${backend}&model=${model}`,{waitUntil:"domcontentloaded"});
      await page.waitForFunction(()=>window.measurementResult||window.measurementError,{timeout:120000});
      const result=await page.evaluate(()=>({result:window.measurementResult,error:window.measurementError}));
      if(result.error){report.unavailable.push({backend,model,reason:result.error});if(backend==="wasm")process.exitCode=1;}
      else report.measurements.push({...result.result,model_sha256:await hash(`dist/models/${model}`),inputs_sha256:await hash(`dist/models/${model.replace("-int8","").replace(".onnx","")}-timing-inputs.json`),runtime_version:"1.23.2"});
    }
  }
}finally{await browser.close();await writeFile(process.env.BROWSER_TIMING_REPORT??"../runs/browser-timing.json",JSON.stringify(report,null,2)+"\n");console.log(JSON.stringify({measurements:report.measurements.map(x=>({model:x.model,backend:x.backend,calls:x.calls})),unavailable:report.unavailable},null,2));}
