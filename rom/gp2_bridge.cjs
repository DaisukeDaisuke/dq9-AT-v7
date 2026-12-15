// Supplied node-dq9-tools_v2 decoder; stdin/stdout only, no extracted files.
require('./gp2.js');
const fs = require('fs');
const files = globalThis.NdsFontGp2.parseGp2(new Uint8Array(fs.readFileSync(0)));
process.stdout.write(JSON.stringify(files.map(f=>[f.path,Buffer.from(f.data).toString('base64')])));