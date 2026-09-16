export interface ObservationState {
  tip: number[]; object: number[]; goal: number[]; yaw: number;
  joints: number[]; velocities: number[]; action: number[];
}
export function observe(state: ObservationState): Float32Array {
  return new Float32Array([...state.tip,...state.object,...state.goal,
    Math.cos(state.yaw),Math.sin(state.yaw),...state.joints,...state.velocities,...state.action]);
}
export function history(previous: Float32Array, current: Float32Array): Float32Array {
  const result=new Float32Array(previous.length+current.length);
  result.set(previous); result.set(current,previous.length); return result;
}
export function solve(matrix: number[][], vector: number[]): number[] {
  const n=vector.length;
  const a=matrix.map((row,i)=>[...row,vector[i]]);
  for(let i=0;i<n;i++) {
    let pivot=i;
    for(let j=i+1;j<n;j++) if(Math.abs(a[j][i])>Math.abs(a[pivot][i])) pivot=j;
    [a[i],a[pivot]]=[a[pivot],a[i]];
    const scale=a[i][i];
    if(Math.abs(scale)<1e-14) throw new Error("The control system needs a reset.");
    for(let k=i;k<=n;k++) a[i][k]/=scale;
    for(let j=0;j<n;j++) if(j!==i) {
      const ratio=a[j][i];
      for(let k=i;k<=n;k++) a[j][k]-=ratio*a[i][k];
    }
  }
  return a.map(row=>row[n]);
}
