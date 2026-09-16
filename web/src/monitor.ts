export function actionSpread(chunks:number[][][]):number {
  const values=chunks.map(chunk=>chunk.flat());
  return values[0].reduce((total,_,column)=>{
    const mean=values.reduce((sum,row)=>sum+row[column],0)/values.length;
    return total+values.reduce((sum,row)=>sum+(row[column]-mean)**2,0)/values.length;
  },0)/values[0].length;
}

export class RollingMonitor {
  private values:number[][]=[];
  constructor(readonly thresholds:number[],readonly window=5,readonly rule:"both"|"either"="both"){}
  reset(){this.values=[];}
  update(novelty:number,spread:number){
    this.values.push([novelty,spread]);if(this.values.length>this.window)this.values.shift();
    const means=[0,1].map(i=>this.values.reduce((sum,row)=>sum+row[i],0)/this.values.length);
    const ratios=means.map((x,i)=>x/Math.max(this.thresholds[i],1e-12));
    const score=this.rule==="either"?Math.max(...ratios):Math.min(...ratios);
    return {score,alarm:score>1};
  }
}
