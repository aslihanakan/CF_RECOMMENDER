import test from 'node:test';
import assert from 'node:assert/strict';
import {watchlistKey,parseWatchlist,toggleWatchlist,tastePlatforms} from '../src/watchlist.ts';
const game={item_idx:3,parent_asin:'A',title:'Test Game',item_type:'game',platform:'PC',store:null,price:null,image_url:null,rank:2,score:.8};
test('watchlist adds and removes by item index without retaining rank',()=>{
 const list=toggleWatchlist([],game);
 assert.equal(list.length,1);
 assert.equal(list[0].rank,undefined);
 assert.equal(list[0].score,undefined);
 assert.deepEqual(toggleWatchlist(list,game),[]);
});
test('guest and each user have separate storage keys',()=>{
 const keys=[watchlistKey(),watchlistKey('Alice'),watchlistKey('Bob'),watchlistKey('alice'),watchlistKey('guest')];
 assert.equal(new Set(keys).size,keys.length);
});
test('watchlist persists valid records and rejects corrupt or duplicate ones',()=>{
 assert.deepEqual(parseWatchlist('{'),[]);
 assert.deepEqual(parseWatchlist('{}'),[]);
 assert.deepEqual(parseWatchlist(JSON.stringify([null,game,game,{item_idx:-1,title:'X'}])),[game]);
});
test('taste profile counts actual selected platform labels',()=>{
 assert.deepEqual(tastePlatforms([game,{...game,platform:'Xbox One'},{...game,item_idx:4}]),[['PC',2],['Xbox One',1]]);
 assert.deepEqual(tastePlatforms([]),[]);
});
