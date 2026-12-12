import type {Game} from './api';
export const PAGE_SIZE=30;
export function pageNumbers(current:number,total:number):(number|string)[]{
 const nums=[...new Set([1,total,current-2,current-1,current,current+1,current+2].filter(x=>x>=1&&x<=total))].sort((a,b)=>a-b);
 return nums.flatMap((n,i)=>i&&n-nums[i-1]>1?['gap-'+n,n]:[n]);
}
export function filterGames(games:Game[],term:string,platform:string,sort:string){
 const q=term.trim().toLowerCase(),p=platform.toLowerCase();
 return games.filter(g=>(!q||g.title.toLowerCase().includes(q))&&(!p||(g.platform||'').toLowerCase().includes(p))).sort((a,b)=>
 sort==='price-low'?(a.price??Infinity)-(b.price??Infinity)||a.title.localeCompare(b.title):
 sort==='price-high'?(b.price??-Infinity)-(a.price??-Infinity)||a.title.localeCompare(b.title):
 sort==='title-desc'?b.title.localeCompare(a.title):a.title.localeCompare(b.title));
}
export function paginate(games:Game[],requested:number){
 const totalPages=Math.max(1,Math.ceil(games.length/PAGE_SIZE));
 const page=Math.min(totalPages,Math.max(1,Number.isFinite(requested)?Math.floor(requested):1));
 return {page,totalPages,items:games.slice((page-1)*PAGE_SIZE,page*PAGE_SIZE)};
}
