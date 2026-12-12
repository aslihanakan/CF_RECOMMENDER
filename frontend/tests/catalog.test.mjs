import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {filterGames,paginate,pageNumbers} from '../src/catalog.ts';
const games=JSON.parse(readFileSync(new URL('../public/catalog.json',import.meta.url)));
test('real catalog has unique ids and valid metadata',()=>{
 assert.equal(new Set(games.map(g=>g.item_idx)).size,games.length);
 assert.ok(games.length>10000);
 assert.ok(games.every(g=>g.item_type==='game'&&Number.isInteger(g.item_idx)&&g.title));
});
test('30 records per page, last page and no overlap',()=>{
 const a=paginate(games,1),b=paginate(games,2),last=paginate(games,999999);
 assert.equal(a.items.length,30);assert.equal(b.items.length,30);
 assert.equal(last.page,Math.ceil(games.length/30));assert.equal(last.items.length,games.length%30||30);
 assert.ok(!a.items.some(g=>b.items.some(h=>g.item_idx===h.item_idx)));
});
test('search and platform filters, empty and invalid page',()=>{
 const r=filterGames(games,'zelda','Nintendo','title');
 assert.ok(r.length>0);assert.ok(r.every(g=>g.title.toLowerCase().includes('zelda')&&g.platform.includes('Nintendo')));
 assert.equal(paginate(filterGames(games,'zzzznotagame','','title'),5).items.length,0);
 assert.equal(paginate(games,NaN).page,1);
});
test('ascending and descending prices with unavailable prices last',()=>{
 const sample=[{title:'X',price:null},{title:'A',price:50},{title:'B',price:1}];
 assert.deepEqual(filterGames(sample,'','','price-low').map(g=>g.price),[1,50,null]);
 assert.deepEqual(filterGames(sample,'','','price-high').map(g=>g.price),[50,1,null]);
});
test('page numbers include first, current, last and ellipses',()=>{
 assert.deepEqual(pageNumbers(1,368),[1,2,3,'gap-368',368]);
 assert.deepEqual(pageNumbers(100,368),[1,'gap-98',98,99,100,101,102,'gap-368',368]);
 assert.deepEqual(pageNumbers(1,1),[1]);
});

test('mislabeled hardware and media are excluded, real games are retained',()=>{
 const ids=new Set(games.map(g=>g.item_idx));
 for(const id of [10074,3901,412,17221,13980,16603,25522,2755,3372,9689])assert.ok(!ids.has(id),'non-game '+id);
 for(const id of [0,264,1304,2979,4701,19521,21959])assert.ok(ids.has(id),'real game '+id);
});

test('second pass removes consoles, VR hardware, non-video-game products and non-standalone content',()=>{
 const ids=new Set(games.map(g=>g.item_idx));
 for(const id of [12707,22959,6086,9479,11681,19326,24844,8374,6961,9508,10082,12567,13781,15696,23832,5627,16731,2911,21874,23809,6901,12094,2704,6490]){
  assert.ok(!ids.has(id),'non-game '+id);
 }
});
test('real games, collector editions, supported VR/game bundles and digital games survive second pass',()=>{
 const ids=new Set(games.map(g=>g.item_idx));
 for(const id of [5586,6468,6059,2543,708,17623,8387,4701,19521,21959,14253,18812,19243,19253,18601,20344,2067,16341]){
  assert.ok(ids.has(id),'real game '+id);
 }
 assert.ok(games.some(g=>g.platform==='PlayStation 4'));
 assert.ok(games.some(g=>g.platform==='PC'));
});
