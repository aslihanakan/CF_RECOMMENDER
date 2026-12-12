import test from 'node:test';
import assert from 'node:assert/strict';
import {samePreferences,preferenceStatus} from '../src/preferences.ts';
const games=(...ids)=>ids.map(item_idx=>({item_idx}));
test('removing one of three saved games blocks updated recommendations until a valid selection is saved',()=>{
 assert.deepEqual(preferenceStatus(games(1,2),games(1,2,3),true),{dirty:true,canSave:false});
});
test('removing one of four is a valid but unsaved draft',()=>{
 assert.deepEqual(preferenceStatus(games(1,2,3),games(1,2,3,4),true),{dirty:true,canSave:true});
});
test('saving a replacement clears the dirty flag',()=>{
 assert.equal(preferenceStatus(games(1,2,4),games(1,2,3),true).dirty,true);
 assert.equal(preferenceStatus(games(1,2,4),games(1,2,4),true).dirty,false);
});
test('adding then undoing the same selection leaves no pending changes',()=>{
 assert.equal(samePreferences(games(1,2,3),games(3,2,1)),true);
 assert.equal(preferenceStatus(games(1,2,3),games(3,2,1),true).dirty,false);
});
test('guests and accounts still loading do not get a false dirty state',()=>{
 assert.equal(preferenceStatus(games(1,2,3),undefined,true).dirty,false);
 assert.equal(preferenceStatus(games(1,2,3),undefined,false).dirty,false);
 assert.equal(preferenceStatus(games(1,2,3),[],true).dirty,true);
});
