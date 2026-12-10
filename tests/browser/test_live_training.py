"""Browser regression: live server history must survive polling between checkpoints."""
import os
import sys
from playwright.sync_api import sync_playwright

base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8787"
with sync_playwright() as pw:
    options = {"executable_path": os.environ["MLX_TEST_CHROMIUM"]} if os.environ.get("MLX_TEST_CHROMIUM") else {}
    browser = pw.chromium.launch(**options)
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.goto(base)
    result = page.evaluate("""()=>{
      const p={id:'live-test',name:'Teste',status:'Treinando',step:5,per_epoch:936,total:null,auto:true,
        history:[[5,.2174]],progress:{step:6,ema:.2224},engine:'transformer-causal-v1',path:'/tmp/teste'};
      function advance(changes){Object.assign(p,changes);return mergeLiveCurves([p],'test')[0]}
      advance({});
      const current=advance({progress:{step:7,ema:.2242}});
      const c=card(current);
      const lines=c.querySelector('.plot path[stroke="currentColor"]').getAttribute('d').split('L').length;
      const saved=advance({step:7,history:[[5,.2174],[6,.2224],[7,.2242]],progress:{step:8,ema:.23}});
      const resumed=advance({progress:{step:7,ema:.2242}});
      const missed=advance({progress:{step:10,ema:.25,history:[[8,.23],[9,.24],[10,.25]]}});
      return {points:current.live_history,lines,epoch:c.querySelector('.stat .big').textContent,
        saved:saved.live_history,resumed:resumed.live_history,missed:missed.live_history};
    }""")
    assert result["points"] == [[6,.2224],[7,.2242]], result
    assert result["lines"] == 3, result
    assert "0,007" in result["epoch"], result
    assert result["saved"] == [[8,.23]], result
    assert result["resumed"] == [], result
    assert result["missed"] == [[8,.23],[9,.24],[10,.25]], result
    print("OK: pontos acumulados, checkpoint, retomada e progresso fracionário.", result)
    browser.close()
