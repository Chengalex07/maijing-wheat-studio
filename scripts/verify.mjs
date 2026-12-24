import assert from "node:assert/strict";
import {readFileSync,existsSync,readdirSync} from "node:fs";
import {createHash} from "node:crypto";
const hash=createHash("sha256").update(readFileSync(new URL("../server/model.bin",import.meta.url))).digest("hex");
assert.equal(hash,"89fdcea786633885fb3142385c36a1d98635d30cedad0c58f8d40a5fa88893e7");
assert(!existsSync(new URL("../public/model.bin",import.meta.url)));
const publicFiles=readdirSync(new URL("../public/",import.meta.url)).sort();
assert.deepEqual(publicFiles,["app.js","design.js","hero-mask.png","index.html","label","pako.js","sample","style.css","supplement","theme-init.js","utif.js"]);
console.log("verified server model hash and static file allowlist");
