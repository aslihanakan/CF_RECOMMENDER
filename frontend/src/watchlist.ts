import type {Game} from './api';
export const watchlistKey=(username?:string)=>'gamerec-watchlist-v1:'+ (username? 'user:'+encodeURIComponent(username):'guest');
export function parseWatchlist(raw:string|null):Game[]{
 try {
  const value:unknown=JSON.parse(raw||'[]');
  if(!Array.isArray(value))return [];
  const seen=new Set<number>();
  return value.filter((g):g is Game=>{
   if(!g||!Number.isInteger(g.item_idx)||g.item_idx<0||typeof g.title!=='string'||seen.has(g.item_idx))return false;
   seen.add(g.item_idx);return true;
  });
 }catch{return []}
}
export function toggleWatchlist(list:Game[],game:Game):Game[]{
 if(list.some(g=>g.item_idx===game.item_idx))return list.filter(g=>g.item_idx!==game.item_idx);
 // Rankings and scores belong to one response, not the saved game.
 const {rank,score,...item}=game;
 return [...list,item];
}
export function tastePlatforms(games:Game[]){
 const counts=new Map<string,number>();
 for(const game of games){const p=game.platform||'Unknown platform';counts.set(p,(counts.get(p)||0)+1)}
 return [...counts].sort((a,b)=>b[1]-a[1]||a[0].localeCompare(b[0]));
}
