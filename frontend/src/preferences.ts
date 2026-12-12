type Indexed = {item_idx:number};
export function samePreferences(a:readonly Indexed[],b:readonly Indexed[]):boolean {
 const left=new Set(a.map(g=>g.item_idx)),right=new Set(b.map(g=>g.item_idx));
 return left.size===right.size&&[...left].every(id=>right.has(id));
}
export function preferenceStatus(draft:readonly Indexed[],saved:readonly Indexed[]|undefined,authenticated:boolean){
 const dirty=authenticated&&saved!==undefined&&!samePreferences(draft,saved);
 return {dirty,canSave:draft.length>=3&&draft.length<=5};
}
