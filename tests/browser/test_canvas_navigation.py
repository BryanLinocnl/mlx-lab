"""Run against an MLX Lab panel: python test_canvas_navigation.py [base URL]."""
import sys
from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8787"
HTML = """
<h1>Café da Casa</h1>
<nav><a href="/">Home</a> <a href="#contato">Contato</a>
<a href="sobre.html#equipe">Sobre Nós</a>
<a href="/inexistente">Ausente</a>
<a href="https://example.com/">Externo</a></nav>
<div style="height:1200px"></div><h2 id="contato">Contato do café</h2>
"""
ABOUT = """
<h1>Sobre o café</h1><a href="/">Home</a>
<div style="height:1200px"></div><h2 id="equipe">Nossa equipe</h2>
"""
with sync_playwright() as pw:
    import os
    options = {"executable_path": os.environ["MLX_TEST_CHROMIUM"]} if os.environ.get("MLX_TEST_CHROMIUM") else {}
    browser = pw.chromium.launch(**options)
    page = browser.new_page(viewport={"width": 1440, "height": 850})
    page.goto(BASE)
    page.evaluate("""html=>{studio.hidden=false;document.body.classList.add('studio-open');
      PG.info={name:'Teste',capabilities:{}};PG.conv=[{role:'assistant',parts:[
      {type:'code',language:'html',code:html}]}];PG.cvSel=0;PG.cvAnchor='';
      rebuildCanvas();showRight('paneCanvas');PG.cvView='preview';renderCanvas()}""", HTML)
    frame = page.frame_locator(".cv-frame")
    frame.get_by_text("Home", exact=True).click()
    frame.get_by_role("heading", name="Café da Casa").wait_for()
    assert frame.locator("#contato").count() == 1
    assert not frame.get_by_role("heading", name="Projetos").count()
    frame.get_by_text("Contato", exact=True).click()
    page.wait_for_timeout(150)
    assert frame.locator("#contato").evaluate("el=>el.getBoundingClientRect().top < innerHeight")
    frame.get_by_text("Home", exact=True).click()
    page.wait_for_timeout(150)
    assert frame.locator("h1").evaluate("el=>el.getBoundingClientRect().top < innerHeight")
    frame.get_by_text("Ausente", exact=True).click()
    frame.get_by_role("status").get_by_text("Página não gerada no Canvas: /inexistente").wait_for()
    frame.get_by_text("Externo", exact=True).click()
    frame.get_by_role("status").get_by_text("Link externo não aberto na prévia.").wait_for()
    # Add a real second page to the same generated response, then navigate.
    page.evaluate("""about=>{PG.conv[0].parts.push({type:'code',language:'html',name:'sobre.html',code:about});
      rebuildCanvas();renderCanvas()}""", ABOUT)
    frame.get_by_text("Sobre Nós", exact=True).click()
    frame.get_by_role("heading", name="Sobre o café").wait_for()
    assert page.inner_text("#cvPickerLabel") == "sobre.html"
    frame.locator("#equipe").wait_for()
    page.wait_for_timeout(150)
    assert frame.locator("#equipe").evaluate("el=>el.getBoundingClientRect().top < innerHeight")
    frame.get_by_text("Home", exact=True).click()
    frame.get_by_role("heading", name="Café da Casa").wait_for()
    assert page.inner_text("#cvPickerLabel") == "trecho-1.html"
    print("OK: Home, âncoras, páginas do Canvas, links ausentes e externos.")
    browser.close()
