import http.client
import json
import subprocess
from pathlib import Path
import tempfile
import threading
import unittest

import server


def game(seat=1, winner=1):
    return dict(Seed=7, Seat=seat, Primary="龙海盗战", Opponent="法", Winner=winner)


def line(**kwargs):
    return json.dumps(game(**kwargs)).encode() + b"\n"


class MonitorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "cache"
        self.run = self.root / "gae-test"
        self.folder = self.run / "rollout_04"
        self.folder.mkdir(parents=True)

    def snapshot(self):
        data = server.collect(self.root, self.cache)
        self.assertEqual(set(data), {"updated", "runs"})
        result, = data["runs"]
        self.assertEqual(set(result), {"started", "updated", "settings", "id", "rounds"})
        self.assertGreaterEqual(result["started"], 0)
        return result["rounds"]

    def test_incremental_retry_and_cleanup(self):
        src = self.folder / "self-7.partial.jsonl"
        huge = line()[:-2] + b',"blob":"' + b"x" * 3000000 + b'"}\n'
        src.write_bytes(huge + line(winner=0)[:22])
        def stats():
            return self.snapshot()[0]["train"]["self"]
        self.assertEqual(stats(), [dict(deck="龙海盗战", seat=1, w=1, d=0, n=1)])
        with src.open("ab") as out:
            out.write(line(winner=0)[22:])
        self.assertEqual(stats()[0]["d"], 1)
        self.assertEqual(stats()[0]["n"], 2)
        dest = self.folder / "self-7.jsonl"
        src.replace(dest)
        self.assertEqual(stats()[0]["n"], 2)
        src.write_bytes(line(seat=2))
        src.replace(dest)
        expected = [dict(deck="龙海盗战", seat=2, w=0, d=0, n=1)]
        self.assertEqual(stats(), expected)
        dest.unlink()
        self.assertEqual(stats(), expected)

    def test_sources_and_metrics(self):
        for kind in ("legacy", "pool"):
            (self.folder / (kind + "-1.jsonl")).write_bytes(line() + line(seat=2))
        log = self.run / "metrics.jsonl"
        log.write_bytes(b'{"rl_iter":2,"x":1}\n{"rl_iter":2,"x":3}\n{"rl_')
        old, live = self.snapshot()
        self.assertEqual(old["metrics"], dict(rl_iter=2, x=3))
        self.assertTrue(old["trained"])
        self.assertFalse(live["trained"])
        self.assertEqual(live["iter"], 4)
        self.assertEqual(live["metrics"], {})
        self.assertEqual(live["train"]["self"], [])
        for k in ("legacy", "pool"):
            self.assertEqual([v["seat"] for v in live["train"][k]], [1, 2])
        log.unlink()
        self.assertEqual(self.snapshot()[0], old)

    def test_checkpoint_and_incremental_eval(self):
        checkpoint = self.run / "iter_04.pt"
        checkpoint.touch()
        (self.run / "iter_05.pt.tmp").write_bytes(b"partial")
        current, = self.snapshot()
        self.assertFalse(current["trained"])
        checkpoint.write_bytes(b"not a model")
        self.assertTrue(self.snapshot()[0]["trained"])
        checkpoint.unlink()
        folder = self.run / "eval_iter_04/shards"
        folder.mkdir(parents=True)
        current, = self.snapshot()
        self.assertTrue(current["trained"])
        self.assertTrue(current["evaluating"])
        self.assertEqual(current["eval"], [])
        for seat in (1, 2):
            (folder / f"{seat}.json").write_text(json.dumps(dict(rows=[game(), game(seat)])))
            self.assertEqual(sum(x["n"] for x in self.snapshot()[0]["eval"]), seat)

    def test_deck_totals(self):
        script = """
        const assert = require('node:assert/strict');
        const source = require('fs').readFileSync('app.js','utf8');
        const lucide = {createIcons(){}}, document = {querySelectorAll:()=>[]};
        const [read,score] = eval(source.slice(0,source.indexOf('function observe('))+
          source.slice(source.indexOf('function games('),source.indexOf('const heads='))+';[collect,stats]');
        const game = (n,w,d,seat=1)=>({deck:'a',seat,n,w,d});
        const rounds = [[game(50,50,0)], [game(1,1,0),game(8,8,0,2)], [], [game(3,0,1)]]
          .map((evals,iter)=>({iter,eval:evals,trained:true}));
        const result = i=>read(rounds,r=>r.eval,i,1).decks.get('a').map(score);
        assert.deepEqual(result(0)[1],{rate:null,n:0});
        assert.deepEqual(result(2),[{rate:null,n:0},{rate:1,n:1}]);
        assert.deepEqual(result(3),[{rate:1/6,n:3},{rate:1.5/4,n:4}]);
        """
        subprocess.run(["node", "-e", script], cwd=Path(__file__).parent, check=True)

    def test_dashboard_progress(self):
        script = r"""
        const assert = require('node:assert/strict');
        const source = require('fs').readFileSync('app.js','utf8');
        const lucide = {createIcons(){}}, document = {querySelectorAll:()=>[]};
        const progress = eval(source.slice(0,source.indexOf('function observe('))+';snapshot');
        const round = (iter,n)=>({iter,trained:true,metrics:{},evaluating:true,
          eval:n?[{n,w:0,d:0}]:[]});
        const run = {id:'ppo-stage2-a0-turn',settings:{},rounds:[round(0,400)]};
        assert.match(progress(run).validation.name,/待验证/);
        run.rounds.push(round(2,400),round(4,400),round(8,0));
        assert.match(progress(run).validation.detail,/0\/400/);
        run.rounds[3].eval = [{n:300,w:0,d:0}];
        run.rounds[3].metrics.overall = .5;
        const p = progress(run);
        assert.equal(p.done,3);
        assert.equal(p.plan,8);
        assert.match(p.validation.name,/2\/3/);
        assert.match(p.validation.detail,/第 8 轮 300\/400 局 · 75.0%/);
        run.rounds[3].eval[0].n = 400;
        assert.match(progress(run).validation.name,/已完成/);
        run.id = 'ppo-stage2-a3-step';
        assert.equal(progress(run).validation.name,'补充验证');
        run.rounds = [round(0,400)];
        assert.equal(progress(run).validation.name,'验证未启用');
        run.id = 'other';
        run.settings.eval_seeds = '0';
        assert.equal(progress(run).validation.ratio,0);
        const fourth = round(4,800);
        fourth.metrics = {early_stops:1,optimizer_steps:27,train_wall_s:54};
        fourth.steps = [{step:27,total:517,elapsed_s:27}];
        const dae = {id:'rl-vqp-dae-v1',settings:{eval_seeds:400,eval_iters:'4'},rounds:[fourth]};
        const logged = progress(dae);
        assert.equal(logged.training.name,'训练 · 提前停止（KL）');
        assert.equal(logged.training.detail,'第 4 轮 27/517 步 · 5.2%');
        assert.equal(logged.training.speed,1);
        assert.equal(logged.validation.ratio,1);
        fourth.metrics.early_stops = 0;
        assert.equal(progress(dae).training.name,'训练 · 已完成');
        fourth.metrics.early_stops = 1;
        delete fourth.steps;
        const summary = progress(dae).training;
        assert.equal(summary.name,'训练 · 提前停止（KL）');
        assert.equal(summary.detail,'第 4 轮 27 步');
        assert.equal(summary.ratio,0);
        assert.equal(summary.speed,.5);
        """
        subprocess.run(["node", "-e", script], cwd=Path(__file__).parent, check=True)

    def test_parallel_progress(self):
        script = r"""
        const assert = require('node:assert/strict');
        const source = require('fs').readFileSync('app.js','utf8');
        const lucide = {createIcons(){}}, document = {querySelectorAll:()=>[]};
        const {snapshot,observe,progressRow} = eval(source.slice(0,source.indexOf('function point('))+
          ';({snapshot,observe,progressRow})');
        const step=(step,elapsed_s)=>({step,total:540,elapsed_s});
        const r1={iter:1,trained:true,metrics:{train_steps_per_s:9},eval:[]};
        const r2={iter:2,trained:true,metrics:{},eval:[{n:50}],train:{self:[{n:200}]},
          steps:[step(510,840),step(540,882.212)]};
        const r3={iter:3,metrics:{},eval:[],train:{self:[{n:20}]}};
        const run={id:'rl-vqp-dae-v1',settings:{iters:8,seeds_per_iter:100,group_k:1,
          eval_seeds:50},rounds:[r1,r2,r3]};
        run.progress=snapshot(run);
        const html=progressRow(run);
        assert.equal(run.progress.validation.ratio,.5);
        assert.equal(run.progress.training.speed,540/882.212);
        assert.equal(html.match(/--fill:/g).length,3);
        assert.match(html,/已训练 2\/8 轮/);
        assert.ok(html.includes('<b>采样中</b>'));
        assert.match(html,/第 3 轮 20\/200 局/);
        assert.match(html,/已完成.*第 2 轮 540\/540 步 · 100.0%.*0.612 步\/秒 · 本轮均速/);
        r2.trained=false;
        r2.eval=[];
        r2.steps=[step(240,360),step(270,400)];
        for(const t of [0,10,20]){
          r3.train.self[0].n=20+t;
          run.progress=snapshot(run);
          observe(run,t);
        }
        assert.equal(run.progress.sample.live,3600);
        assert.equal(run.progress.training.ratio,.5);
        assert.ok(progressRow(run).includes('<b>训练中</b>'));
        assert.match(progressRow(run),/训练中.*第 2 轮 270\/540 步.*0.75 步\/秒 · 近期均速/);
        run.rounds.pop();
        assert.equal(snapshot(run).sample.ratio,1);
        r2.steps=[];
        r2.trained=true;
        run.progress=snapshot(run);
        assert.match(progressRow(run),/9 步\/秒 · 第 1 轮均速/);
        delete run.settings.iters;
        r1.steps=[step(540,600)];
        r2.metrics={optimizer_steps:600,train_wall_s:300,games_per_hr:123.7};
        r2.eval=[{n:100}];
        run.progress=snapshot(run);
        const updated=progressRow(run);
        assert.ok(!updated.includes('/—'));
        assert.ok(updated.includes('验证 1 轮 · 本轮完成'));
        assert.ok(updated.includes('124 局/小时'));
        assert.match(updated,/第 2 轮 600\/600 步.*2 步\/秒 · 第 2 轮均速/);
        """
        subprocess.run(["node", "-e", script], cwd=Path(__file__).parent, check=True)

    def test_eval(self):
        folder = self.run / "eval_iter_03/shards"
        folder.mkdir(parents=True)
        path = folder / "7.json"
        path.write_text("{")
        self.assertEqual(self.snapshot()[0]["eval"], [])
        path.write_text(json.dumps(dict(rows=[game(), game(), game(2, 0)])))
        rows = self.snapshot()[0]["eval"]
        self.assertEqual([v["n"] for v in rows], [1, 1])
        self.assertEqual(rows[1]["d"], 1)
        path.unlink()
        self.assertEqual(self.snapshot()[0]["eval"], rows)

    def test_baseline_pairing(self):
        info = dict(first=7, seeds=1, ckpt="a", mode="pure", opp_mode="search",
                    opp_ckpt="b", decks="standard", primary_decks="all", engine_dll=None)
        rows = {(7, seat): ("a", "b", seat) for seat in (1, 2)}
        base = (info, rows)
        settings = dict(init_ckpt="a")
        self.assertEqual(server.baseline(base, base, settings), rows)
        for bad in (dict(first=8), dict(opp_mode="pure"), dict(opp_ckpt="c")):
            self.assertFalse(server.baseline(base, (dict(info, **bad), rows), settings))
        self.assertFalse(server.baseline(base, (info, {}), settings))

    def test_cross_decks_eval_no_overwrite(self):
        self.folder.rmdir()
        folder = self.run / "eval_iter_01"
        shards = folder / "shards"
        shards.mkdir(parents=True)
        for swap in (0, 1):
            rows = [dict(game(seat), Seed=6694000, Swap=swap) for seat in (1, 2)]
            (shards / f"6694000_s{swap}.json").write_text(json.dumps(
                dict(cross_decks=True, swap_decks=swap, rows=rows)))
        cross = dict(complete_seeds=1, mirror_gains=1, mirror_losses=0, mirror_ties=1)
        (folder / "summary.json").write_text(json.dumps(dict(
            mode="pure", cross_decks=True, cross_stats=cross, stats=dict(overall=.5, games=4))))
        result, = self.snapshot()
        self.assertEqual([x["n"] for x in result["eval"]], [2, 2])
        self.assertEqual(result["eval_meta"], dict(mode="pure", cross_decks=True,
                                                   cross_stats=cross, overall=.5, games=4))
        cache = self.cache / (self.run.name + ".json")
        data = json.loads(cache.read_bytes())
        for path in shards.glob("*.json"):
            for row in data["records"][str(path)]["value"]:
                row.pop()
            path.unlink()
        cache.write_text(json.dumps(data))
        self.assertEqual(self.snapshot(), [result])

    def test_dual_track_eval_search(self):
        self.folder.rmdir()
        files = []
        for suffix, winner in (("01", 1), ("01_search", 2), ("02_search", 1)):
            path = self.run / ("eval_iter_" + suffix) / "shards" / "7.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(rows=[game(winner=winner)])))
            files.append(path)
        (files[1].parent.parent / "summary.json").write_text('{"mode":"search"}')
        first, second = self.snapshot()
        self.assertEqual(first["eval"][0]["w"], 1)
        self.assertEqual(first["eval_search"][0]["w"], 0)
        self.assertEqual(first["eval_search_meta"], {"mode": "search"})
        self.assertEqual(second["iter"], 2)
        self.assertTrue(second["trained"] and second["evaluating"])
        self.assertEqual(second["eval"], [])
        self.assertEqual(second["eval_search"][0]["n"], 1)
        for path in files:
            path.unlink()
        self.assertEqual(self.snapshot(), [first, second])

    def test_self_search_cross_both_progress(self):
        script = r"""
        const assert = require('node:assert/strict');
        const source = require('fs').readFileSync('app.js','utf8');
        const lucide = {createIcons(){}}, document = {querySelectorAll:()=>[]};
        const [snapshot,advantage,weightedValue] = eval(source.slice(0,source.indexOf('function observe('))+
          ';[snapshot,advantage,weightedValue]');
        const settings={rl_algo:'self_search',eval_cross_decks:'True',eval_mode:'both',eval_seeds:'200',iters:1};
        const round={iter:1,trained:true,evaluating:true,metrics:{},eval:[{n:400,w:200,d:0}],eval_search:[]};
        const run={id:'rl-selfsearch-v1',settings,rounds:[round]};
        const partial=snapshot(run).validation;
        assert.equal(partial.ratio,.25);
        assert.match(partial.detail,/400\/1,600 局（纯 400 · 搜 0）/);
        round.eval=round.eval_search=[{n:800,w:400,d:0}];
        const full=snapshot(run).validation;
        assert.equal(full.ratio,1);
        assert.equal(full.n,1600);
        assert.match(full.name,/已完成/);
        assert.match(advantage(settings),/SelfSearch/);
        assert.equal(weightedValue({},settings),null);
        """
        subprocess.run(["node", "-e", script], cwd=Path(__file__).parent, check=True)

    def test_http(self):
        with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as httpd:
            httpd.snapshot = json.dumps(server.collect(self.root, self.cache)).encode()
            worker = threading.Thread(target=httpd.serve_forever)
            worker.start()
            try:
                for url, status in [("/api/data", 200), ("/server.py", 404),
                                    ("/../state.json", 404), ("/api/data/more", 404)]:
                    conn = http.client.HTTPConnection(*httpd.server_address, timeout=3)
                    conn.request("GET", url)
                    response = conn.getresponse()
                    self.assertEqual(response.status, status)
                    body = response.read()
                    if status == 200:
                        self.assertEqual(json.loads(body)["runs"][0]["id"], "gae-test")
                    conn.close()
            finally:
                httpd.shutdown()
                worker.join()


if __name__ == "__main__":
    unittest.main()
