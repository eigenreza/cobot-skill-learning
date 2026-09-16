export type ExecutionScheme = "wait" | "switch" | "ensemble" | "rtc";
export type Action = number[];
export interface InferenceTicket {
  identifier: number;
  start: number;
  ready: number;
  previous: Action[];
  weights: number[];
  frozen: boolean[];
}

export function prefixWeights(horizon: number, delay: number, overlap: number): number[] {
  overlap = Math.min(horizon, Math.max(delay, overlap));
  return Array.from({length: horizon}, (_, i) => {
    const c = Math.max(0, Math.min(1, (overlap-i)/Math.max(1, overlap-delay+1)));
    return i < delay ? 1 : i < overlap ? c*Math.expm1(c)/Math.expm1(1) : 0;
  });
}

export class ActionScheduler {
  chunks: {start: number; actions: Action[]}[] = [];
  pending?: {ticket: InferenceTicket; actions?: Action[]};
  nextRequest = 0;
  identifier = 0;
  underflows = 0;
  constructor(readonly scheme: ExecutionScheme = "rtc", readonly horizon = 8, readonly execute = 4) {}
  flush(tick:number){this.chunks=[];this.pending=undefined;this.nextRequest=tick;}
  needsRequest(tick: number): boolean { return !this.pending && tick >= this.nextRequest; }
  begin(tick: number, delay: number): InferenceTicket {
    if (this.pending || delay < 0) throw new Error("Inference is pending or delay is invalid.");
    const overlap = Math.max(0, ...this.chunks.map(x => x.start+x.actions.length-tick));
    const ticket = {identifier: ++this.identifier, start: tick, ready: tick+delay,
      previous: Array.from({length: this.horizon}, (_, i) => this.planned(tick+i)),
      weights: prefixWeights(this.horizon, delay, overlap),
      frozen: Array.from({length: this.horizon}, (_, i) => i < delay)};
    this.pending = {ticket};
    this.nextRequest = tick+(this.scheme === "wait" ? delay+this.execute : Math.max(delay, this.execute));
    return ticket;
  }
  complete(ticket: InferenceTicket, actions: Action[]): boolean {
    if (!this.pending || this.pending.ticket.identifier !== ticket.identifier) return false;
    if (actions.length !== this.horizon || actions.some(x => x.length !== 3 || x.some(v => !Number.isFinite(v))))
      throw new Error("Action chunk has invalid shape or values.");
    this.pending.actions = actions.map(x => [...x]);
    return true;
  }
  planned(tick: number): Action {
    const valid = this.chunks.filter(x => tick >= x.start && tick < x.start+x.actions.length);
    if (!valid.length) return [0, 0, 0];
    if (this.scheme !== "ensemble") {
      const item = valid[valid.length-1];
      return [...item.actions[tick-item.start]];
    }
    const weights = valid.map(x => Math.exp(-0.01*(tick-x.start)));
    const total = weights.reduce((a,b) => a+b, 0);
    return [0,1,2].map(j => valid.reduce((sum,x,i) => sum+weights[i]*x.actions[tick-x.start][j], 0)/total);
  }
  advance(tick: number) {
    if (this.pending?.actions && tick >= this.pending.ticket.ready) {
      const {ticket, actions} = this.pending;
      if (this.scheme !== "ensemble") this.chunks = [];
      this.chunks.push({start: this.scheme === "wait" ? ticket.ready : ticket.start, actions});
      this.pending = undefined;
    }
    this.chunks = this.chunks.filter(x => x.start+x.actions.length > tick);
  }
  action(tick: number): Action {
    this.advance(tick);
    if (this.pending && this.scheme === "wait") return [0,0,0];
    if (!this.chunks.length) this.underflows++;
    return this.planned(tick);
  }
}

export class StopReplanner {
  stoppedSteps=0;
  readonly thresholdSteps:number;
  constructor(seconds:number,controlSeconds=.05){
    if(seconds<=0||controlSeconds<=0)throw new Error("Replanning intervals must be positive.");
    this.thresholdSteps=Math.max(1,Math.ceil(seconds/controlSeconds-1e-9));
  }
  observe(nominal:number[],command:number[],scheduler:ActionScheduler,nextTick:number){
    const stopped=Math.hypot(...nominal)>1e-8&&Math.hypot(...command)<=1e-8;
    this.stoppedSteps=stopped?this.stoppedSteps+1:0;
    if(this.stoppedSteps>=this.thresholdSteps){scheduler.flush(nextTick);this.stoppedSteps=0;return true;}
    return false;
  }
}
