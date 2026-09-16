import puppeteer from "puppeteer-core";
import {writeFile} from "node:fs/promises";
const browser=await puppeteer.launch({executablePath:process.env.CHROME_PATH,headless:true,args:["--enable-unsafe-swiftshader"]});
try{
 const page=await browser.newPage();
 await page.goto((process.env.SITE_URL??"http://localhost:4173/cobot-skill-learning/")+"measure.html?verify=1&backend=wasm",{waitUntil:"domcontentloaded"});
 await page.waitForFunction(()=>window.parityResult||window.parityError,{timeout:120000});
 const report=await page.evaluate(()=>({result:window.parityResult,error:window.parityError}));
 await writeFile("../runs/browser-parity.json",JSON.stringify(report,null,2)+"\n");
 if(report.error)throw Error(report.error);console.log(JSON.stringify(report.result));
}finally{await browser.close();}
