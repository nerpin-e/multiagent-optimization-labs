"""Генератор единого сквозного отчёта DOCX по стандартам СПбГЭТУ «ЛЭТИ» (ГОСТ 7.32-2017)
и шаблону Приложения 1 методического пособия.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

from src.data_gen import compute_sha256, load_dataset


OUTPUT_DOCX = Path("Нерпин-Е-otchet.docx")


def _set_run_font(run, name: str = "Times New Roman", size_pt: float = 14.0, bold: bool = False, italic: bool = False) -> None:
    run.font.name = name
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = RGBColor(0, 0, 0)
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), name)
    rFonts.set(qn("w:hAnsi"), name)
    rFonts.set(qn("w:cs"), name)
    rFonts.set(qn("w:eastAsia"), name)


def _configure_document_styles(doc: Document) -> None:
    """Настроить поля (ЛЭТИ/ГОСТ 7.32), шрифт Times New Roman 14pt, 1.5 интервал и нумерацию."""
    for sec in doc.sections:
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(3.0)
        sec.right_margin = Cm(1.5)
        sec.different_first_page_header_footer = True

        # Номер страницы внизу по центру (со 2-й страницы, на титуле не ставится)
        footer = sec.footer
        fp = footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fp.paragraph_format.first_line_indent = Cm(0)
        fp.paragraph_format.space_before = Pt(0)
        fp.paragraph_format.space_after = Pt(0)

        run_begin = fp.add_run()
        _set_run_font(run_begin, size_pt=12.0)
        fldChar1 = OxmlElement("w:fldChar")
        fldChar1.set(qn("w:fldCharType"), "begin")
        run_begin._r.append(fldChar1)

        run_instr = fp.add_run()
        _set_run_font(run_instr, size_pt=12.0)
        instrText = OxmlElement("w:instrText")
        instrText.set(qn("xml:space"), "preserve")
        instrText.text = " PAGE "
        run_instr._r.append(instrText)

        run_sep = fp.add_run()
        _set_run_font(run_sep, size_pt=12.0)
        fldChar2 = OxmlElement("w:fldChar")
        fldChar2.set(qn("w:fldCharType"), "separate")
        run_sep._r.append(fldChar2)

        run_end = fp.add_run()
        _set_run_font(run_end, size_pt=12.0)
        fldChar3 = OxmlElement("w:fldChar")
        fldChar3.set(qn("w:fldCharType"), "end")
        run_end._r.append(fldChar3)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(14)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.first_line_indent = Cm(1.25)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def _add_p(
    doc: Document,
    text: str = "",
    *,
    bold: bool = False,
    italic: bool = False,
    size: float = 14.0,
    align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.JUSTIFY,
    indent: float = 1.25,
    line_spacing: float = 1.5,
    space_before: float = 0.0,
    space_after: float = 0.0,
    keep_with_next: bool = False,
    font_name: str = "Times New Roman",
):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.first_line_indent = Cm(indent)
    pf.line_spacing = line_spacing
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.keep_with_next = keep_with_next
    if text:
        r = p.add_run(text)
        _set_run_font(r, name=font_name, size_pt=size, bold=bold, italic=italic)
    return p


def _add_mixed_p(
    doc: Document,
    parts: list[tuple[str, bool, bool]],
    *,
    align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.JUSTIFY,
    indent: float = 1.25,
    size: float = 14.0,
):
    """Добавить абзац из фрагментов (text, bold, italic)."""
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.first_line_indent = Cm(indent)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    for txt, bld, itl in parts:
        r = p.add_run(txt)
        _set_run_font(r, size_pt=size, bold=bld, italic=itl)
    return p


def _add_bullet(doc: Document, lead: str, body: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.first_line_indent = Cm(1.25)
    pf.line_spacing = 1.5
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    r1 = p.add_run("– " + lead)
    _set_run_font(r1, size_pt=14.0, bold=bool(lead))
    if body:
        r2 = p.add_run(body)
        _set_run_font(r2, size_pt=14.0, bold=False)


def _add_code_block(doc: Document, code_text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.left_indent = Cm(1.0)
    pf.line_spacing = 1.15
    pf.space_before = Pt(4)
    pf.space_after = Pt(6)
    pPr = p._p.get_or_add_pPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F4F6F8"/>')
    pPr.append(shd)
    r = p.add_run(code_text)
    _set_run_font(r, name="Courier New", size_pt=10.0)


def _add_h1(doc: Document, title: str, page_break: bool = True) -> None:
    if page_break:
        doc.add_page_break()
    _add_p(
        doc,
        title,
        bold=True,
        size=15.0,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        indent=1.25,
        space_before=6.0,
        space_after=8.0,
        keep_with_next=True,
    )


def _add_h2(doc: Document, title: str) -> None:
    _add_p(
        doc,
        title,
        bold=True,
        size=14.0,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        indent=1.25,
        space_before=8.0,
        space_after=4.0,
        keep_with_next=True,
    )


def _style_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:left w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:right w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="444444"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="444444"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def _add_table(
    doc: Document,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths_cm: list[float] | None = None,
    font_pt: float = 11.0,
) -> None:
    """Добавить таблицу по ГОСТ 7.32 (подпись сверху слева, шапка с повтором при переносе)."""
    _add_p(
        doc,
        caption,
        bold=False,
        size=13.0,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        indent=0.0,
        space_before=8.0,
        space_after=3.0,
        keep_with_next=True,
    )

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _style_table_borders(table)

    all_rows = [headers] + rows
    for r_idx, row_vals in enumerate(all_rows):
        row = table.rows[r_idx]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0:
            trPr.append(OxmlElement("w:tblHeader"))

        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if col_widths_cm and c_idx < len(col_widths_cm):
                cell.width = Cm(col_widths_cm[c_idx])
            if r_idx == 0:
                tcPr = cell._tc.get_or_add_tcPr()
                tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="EAECEF"/>'))

            cp = cell.paragraphs[0]
            cp.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            if r_idx == 0:
                cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cp.paragraph_format.first_line_indent = Cm(0)
            cp.paragraph_format.line_spacing = 1.15
            cp.paragraph_format.space_before = Pt(2)
            cp.paragraph_format.space_after = Pt(2)
            run = cp.add_run(str(val))
            _set_run_font(run, size_pt=font_pt, bold=(r_idx == 0))

    _add_p(doc, "", size=6.0, indent=0.0, space_before=0.0, space_after=4.0)


def _add_figure(doc: Document, img_path: str | Path, caption: str, width_cm: float = 16.0) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.first_line_indent = Cm(0)
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Cm(width_cm))

    _add_p(
        doc,
        caption,
        size=12.0,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        indent=0.0,
        line_spacing=1.15,
        space_before=2.0,
        space_after=8.0,
    )


def _build_title_page(doc: Document) -> None:
    """Сформировать титульный лист по стандартам СПбГЭТУ «ЛЭТИ»."""
    _add_p(
        doc,
        "МИНИСТЕРСТВО НАУКИ И ВЫСШЕГО ОБРАЗОВАНИЯ РОССИЙСКОЙ ФЕДЕРАЦИИ",
        bold=True,
        size=12.0,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        indent=0.0,
        line_spacing=1.15,
        space_after=4.0,
    )
    _add_p(
        doc,
        "Федеральное государственное автономное образовательное учреждение высшего образования\n"
        "«Санкт-Петербургский государственный электротехнический университет «ЛЭТИ»\n"
        "им. В.И. Ульянова (Ленина)» (СПбГЭТУ «ЛЭТИ»)",
        bold=True,
        size=12.0,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        indent=0.0,
        line_spacing=1.15,
        space_after=10.0,
    )
    _add_p(
        doc,
        "Факультет компьютерных технологий и информатики (ФКТИ)\n"
        "Направление подготовки 01.04.02 «Прикладная математика и информатика»",
        size=12.0,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        indent=0.0,
        line_spacing=1.15,
        space_after=36.0,
    )

    _add_p(
        doc,
        "ОТЧЁТ",
        bold=True,
        size=18.0,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        indent=0.0,
        line_spacing=1.2,
        space_after=6.0,
    )
    _add_p(
        doc,
        "по сквозному курсу лабораторных работ № 1–6\n"
        "по дисциплине «Мультиагентные технологии решения оптимизационных задач»",
        bold=True,
        size=14.0,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        indent=0.0,
        line_spacing=1.3,
        space_after=12.0,
    )
    _add_p(
        doc,
        "Трек: A (сквозная учебная задача распределения жилого фонда)\n"
        "Вариант: 1 (полный фонд, R = 31 700 м², 10 институтов, 256 претендентов)",
        size=13.0,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        indent=0.0,
        line_spacing=1.25,
        space_after=48.0,
    )

    # Блок подписей (справа по стандарту ЛЭТИ)
    tbl = doc.add_table(rows=4, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.RIGHT
    tbl.autofit = False
    sign_rows = [
        ("Выполнил:", "студент гр. 1387 Нерпин Е."),
        ("Подпись:", "_________________"),
        ("Проверил:", "Кензин М. Ю."),
        ("Оценка / дата:", "_________________"),
    ]
    for idx, (lbl, val) in enumerate(sign_rows):
        row = tbl.rows[idx]
        c0, c1 = row.cells[0], row.cells[1]
        c0.width = Cm(4.0)
        c1.width = Cm(6.5)
        for cell, txt, b in ((c0, lbl, True), (c1, val, False)):
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.25
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            r = p.add_run(txt)
            _set_run_font(r, size_pt=13.0, bold=b)

    _add_p(doc, "", indent=0.0, space_after=64.0)
    _add_p(
        doc,
        "Санкт-Петербург\n2026",
        size=13.0,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        indent=0.0,
        line_spacing=1.2,
    )


def _load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _git_commit_short() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "local-uncommitted"


def build_report(out_path: Path = OUTPUT_DOCX) -> Path:
    ds = load_dataset("data/var1.json")
    sha_main = compute_sha256("data/var1.json")
    ds_tr = load_dataset("data/var1_truncated.json")
    sha_tr = compute_sha256("data/var1_truncated.json")

    r1 = _load_json("results/lab1.json")
    r2 = _load_json("results/lab2.json")
    r3 = _load_json("results/lab3.json")
    r4 = _load_json("results/lab4.json")
    r5 = _load_json("results/lab5.json")
    r6 = _load_json("results/lab6_summary.json")

    doc = Document()
    _configure_document_styles(doc)

    # Титульный лист
    _build_title_page(doc)

    # Содержание
    doc.add_page_break()
    _add_p(doc, "СОДЕРЖАНИЕ", bold=True, size=15.0, align=WD_ALIGN_PARAGRAPH.CENTER, indent=0.0, space_after=10.0)
    toc_items = [
        "1. Введение (трек, постановка, параметры и проверка данных)",
        "2. Общая методика эксперимента и воспроизводимость",
        "3. Лабораторная работа 1. Аукционный подход к распределению",
        "4. Лабораторная работа 2. Метаэвристики: поиск с запретами и имитация отжига",
        "5. Лабораторная работа 3. Модификации генетического алгоритма",
        "6. Лабораторная работа 4. Роевые алгоритмы многомерной оптимизации",
        "7. Лабораторная работа 5. Локальный поиск в гибридных подходах",
        "8. Лабораторная работа 6. Гиперэвристика и мультиагентный конвейер",
        "9. Сводный анализ всех методов на едином варианте данных",
        "10. Выводы по курсу",
        "11. Журнал использования LLM",
        "12. Приложение: код, воспроизводимость и литература",
    ]
    for item in toc_items:
        _add_p(doc, item, size=13.5, indent=0.0, line_spacing=1.35, space_after=2.0)

    # =========================================================================
    # РАЗДЕЛ 1. ВВЕДЕНИЕ
    # =========================================================================
    _add_h1(doc, "1. ВВЕДЕНИЕ")

    _add_h2(doc, "1.1. Трек и вариант")
    _add_p(
        doc,
        "Настоящий отчёт объединяет выполнение всех шести лабораторных работ по курсу «Мультиагентные технологии "
        "решения оптимизационных задач» на единой задаче и едином наборе данных. В соответствии с правилом §2.2 и "
        "§6.6 методического пособия выбран сквозной учебный Трек A (задача распределения нового жилого фонда между "
        "институтами ИНЦ СО РАН) и Вариант 1 по Приложению 5 (базовый полный фонд: 7 подъездов, R = 31 700 м², "
        "угловой столбец 140 м² отключён, 10 институтов, 256 претендентов). Трек B (ExAI) не выбирался, так как "
        "работа выполняется на канонической задаче курса, что позволяет строго проверить базовую калибровочную "
        "линию (≥ 190 полностью удовлетворённых хотелок по §18.4) и сопоставить все шесть семейств методов.",
    )

    _add_h2(doc, "1.2. Постановка задачи (общая для всех работ)")
    _add_p(
        doc,
        "В задаче перебираются допустимые привязки «владелец i → квартира a» на дискретном фонде из 385 жилых ячеек "
        "для N = 256 претендентов (допускается также статус «без квартиры» при нехватке профильных квартир). Даже "
        "грубая комбинаторная оценка числа размещений без повторов (385! / (385 − 256)!) превышает 10^400 вариантов "
        "(при n = 30 претендентах на малом срезе — свыше 10^50 перестановок), поэтому прямой перебор принципиально "
        "невозможен. Наиболее жёстким является ограничение уникальности («одна квартира выдаётся не более чем "
        "одному владельцу») в связке с допустимостью по числу комнат, подъезду и этажу, а также переполнением "
        "квот институтов из-за округления вверх («эффект 256 из 255»).",
    )
    _add_p(
        doc,
        "Формальная модель (по §4.5): пусть i ∈ {0, ..., N−1} — индекс владельца с весом статуса w_i ∈ {1.0, 0.9, 0.8, 0.5} "
        "и принадлежностью к институту inst(i) ∈ {0, ..., M−1}; a ∈ {0, ..., 384} — индекс квартиры с площадью s(a), "
        "числом комнат c(a), подъездом h(a) и этажом e(a) ∈ [2, 12]. Бинарная матрица x_{i,a} ∈ {0, 1} (или позиционный "
        "вектор pos_i ∈ A_i ∪ {−1}) должна удовлетворять жёстким ограничениям: (1) ∑_i x_{i,a} ≤ 1 для каждой квартиры a; "
        "(2) ∑_a x_{i,a} ≤ 1 для каждого владельца i; (3) недопустимые назначения (вне допустимого множества A_i с "
        "частичной или полной совместимостью match(i, a) > 0) запрещены. Обобщённый критерий качества максимизируется:",
    )
    _add_p(
        doc,
        "φ(x) = ∑_{i: pos_i ≥ 0} w_i · match(i, pos_i) − λ · ∑_m |spent_m(x) − q_m^eff| − μ · V(x) → max,",
        bold=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        indent=0.0,
        space_before=4.0,
        space_after=4.0,
    )
    _add_p(
        doc,
        "где match(i, a) = 1.0 при точном совпадении комнат, подъезда и этажа (и 0.70 / 0.55 / 0.40 / 0.20 / 0.10 при "
        "частичных уступках по этажу, подъезду или соседней комнатности); spent_m(x) — суммарная площадь квартир "
        "института m; q_m^eff — рабочая расчётная квота института на распределяемый контингент; V(x) — суммарное число "
        "нарушений ограничений 1–3 (дубли квартир и несовместимые назначения). Коэффициент штрафа μ = 50.0 выбран "
        "с запасом выше максимальной допустимой выгоды от одного шага (≤ 1.0 + λ·110 = 6.5 при λ = 0.05), поэтому "
        "любое недопустимое решение гарантированно проигрывает допустимому (§3.5.4).",
    )

    _add_h2(doc, "1.3. Данные: параметры генерации, самопроверка и хеш")
    meta = ds["meta"]
    r_cnts = [sum(1 for o in ds["owners"] if o["rooms"] == r) for r in (1, 2, 3)]
    _add_p(
        doc,
        "Данные сгенерированы детерминированно модулем src/data_gen.py по правилам Приложения 5 (§18.3): "
        "3 обычных подъезда ([99, 61, 41, 61, 99] м²) и 4 элитных ([110, 72, 47, 72, 110] м²), 1-й этаж коммерческий "
        "и исключён, жилые этажи 2–12 (385 ячеек). Фактическая площадь фонда равна 29 997 м² (при номинальном R = 31 700 м² "
        "из configs/var1.yaml). Так как по распределению комнат 1:4, 2:4, 3:2 (в нашем наборе спрос: 96 чел. на 1-комн., "
        "111 на 2-комн., 49 на 3-комн.) в фонде имеется только 7 × 11 = 77 однокомнатных квартир, для полного расселения "
        "часть заявок на 1-комн. жильё объективно переводится в частичное совпадение (теоретический потолок строгих "
        "совпадений составляет 256 − (96 − 77) = 237), а суммарная занимаемая контингентом площадь составляет ~16 827 м² "
        "(R_eff). Использование пропорциональной рабочей квоты q_m^eff = R_eff · n_m / ∑n_j сохраняет строгое соотношение "
        "ставок институтов и делает ограничение квот нетривиальным и активным во всех методах.",
    )

    _add_table(
        doc,
        "Таблица 1.1 — Самопроверка исходного набора данных Варианта 1 (data/var1.json)",
        ["Параметр проверки", "Формула / правило", "Основной набор (var1)", "Усечённый (ЛР 2, §6.7)"],
        [
            ["Число жилых квартир", "подъезды × 11 этажей × 5", f"{meta['total_flats']}", f"{ds_tr['meta']['total_flats']}"],
            ["Площадь жилого фонда, м²", "∑ s(a)", f"{meta['total_fund_area']}", f"{ds_tr['meta']['total_fund_area']}"],
            ["Средняя площадь квартиры, м²", "s̄ = ∑ s(a) / |A|", f"{meta['mean_flat_area']:.2f}", f"{ds_tr['meta']['mean_flat_area']:.2f}"],
            ["Номинальная сумма квот R, м²", "∑ q_m^nom (Прил. 5)", f"{meta['nominal_R']:.0f}", f"{ds_tr['meta']['nominal_R']:.0f}"],
            ["Рабочая сумма квот R_eff, м²", "∑ q_m^eff на контингент", f"{meta['effective_R']:.2f}", f"{ds_tr['meta']['effective_R']:.2f}"],
            ["Сумма комиссий (план / лимит)", "∑ ⌈255·n_m / ∑n⌉ (перебор)", f"{meta['sum_commission_plan']} из {meta['distributed_flats_target']}", f"{ds_tr['meta']['sum_commission_plan']} из {ds_tr['meta']['distributed_flats_target']}"],
            ["Количество владельцев N", "по заявкам институтов", f"{meta['owners_count']} (спрос 1/2/3к: {r_cnts[0]}/{r_cnts[1]}/{r_cnts[2]})", f"{ds_tr['meta']['owners_count']}"],
            ["SHA-256 файла данных", "sha256sum", sha_main[:24] + "...", sha_tr[:24] + "..."],
        ],
        col_widths_cm=[5.2, 4.4, 3.6, 3.3],
    )

    inst_rows = [
        [
            inst["name"],
            str(inst["rates"]),
            str(inst["owners_count"]),
            f"{inst['quota_nominal']:.1f}",
            f"{inst['quota_effective']:.1f}",
            str(inst["commission_flats_plan"]),
        ]
        for inst in ds["institutions"]
    ]
    _add_table(
        doc,
        "Таблица 1.2 — Институты, научные ставки, квоты площади и комиссионные лимиты (Вариант 1)",
        ["Институт", "Ставок n_m", "Заявок", "Ном. квота q_m^nom, м²", "Раб. квота q_m^eff, м²", "Лимит квоты k_m"],
        inst_rows,
        col_widths_cm=[3.2, 2.2, 2.2, 3.3, 3.3, 2.3],
    )
    _add_p(
        doc,
        f"Полный SHA-256 основного файла data/var1.json (паспорт данных): {sha_main}. "
        f"Данные зафиксированы до начала ЛР 1 и не пересобирались на протяжении всех шести работ.",
        size=12.5,
        italic=True,
    )

    # =========================================================================
    # РАЗДЕЛ 2. ОБЩАЯ МЕТОДИКА
    # =========================================================================
    _add_h1(doc, "2. ОБЩАЯ МЕТОДИКА")

    _add_h2(doc, "2.1. Формат хранения решения и общие модули")
    _add_p(
        doc,
        "Во всех дискретных алгоритмах решение представляется в позиционном кодировании — целочисленным вектором "
        "x ∈ {−1, 0, ..., 384}^256, где индекс i соответствует владельцу (упорядоченному канонически по убыванию веса "
        "статуса и числу комнат), а значение x[i] — номеру выданной квартиры (либо −1, если владелец остался без "
        "квартиры). Единый детерминированный оракул ApartmentProblem.oracle_evaluate(x) в src/problem.py строго проверяет "
        "отсутствие дублей квартир и нарушений допустимости. Для траекторных метаэвристик и локального поиска "
        "реализована структура IncrementalState с точным пересчётом Δf при перемещении и парном обмене за время O(1) "
        "(проверено автотестом test_incremental_delta_exactness с точностью 10^-5 относительно полного оракула).",
    )

    _add_h2(doc, "2.2. Протокол воспроизводимости, бюджет и аппаратная платформа")
    _add_p(
        doc,
        f"seed = 42; runs = 10 (серия сидов 42..51 для ЛР 1–3, 5, 6 и 30 прогонов 42..71 для бенчмарков ЛР 4); "
        f"python {sys.version.split()[0]}; commit = {_git_commit_short()}; pip freeze > requirements-frozen.txt.",
        bold=True,
    )
    _add_p(
        doc,
        f"Все расчёты выполнены на вычислительной платформе {platform.system()} ({platform.machine()}), "
        "библиотеки: numpy, matplotlib, pyyaml, python-docx, pytest (полный срез зафиксирован в requirements-frozen.txt). "
        "Для обеспечения гигиены эксперимента (§7.2) сравнение итеративных и популяционных алгоритмов в ЛР 3, 5, 6 и "
        "в сводной таблице §9 проводится при одинаковом бюджете оценок целевой функции — 20 000 вычислений (а для "
        "тестовых функций ЛР 4 — 300 030 вызовов f при популяции 30 и 10 000 итераций).",
    )

    # =========================================================================
    # РАЗДЕЛ 3. ЛАБОРАТОРНАЯ РАБОТА 1
    # =========================================================================
    _add_h1(doc, "3. ЛАБОРАТОРНАЯ РАБОТА 1. АУКЦИОННЫЙ ПОДХОД К РАСПРЕДЕЛЕНИЮ")

    _add_h2(doc, "3.1. Постановка и допущения")
    _add_p(
        doc,
        "В распределённой мультиагентной постановке (§8.1–8.5) квартиры выступают неделимыми ресурсами-лотами, "
        "владельцы и институты — агентами-претендентами, знающими только свои предпочтения и текущую накопленную "
        "площадь института, а жилищная комиссия — аукционистом. В отличие от централизованного жадного алгоритма, "
        "аукцион делает каждое назначение пошагово объяснимым и позволяет без полного перезапуска добавлять новых "
        "претендентов. Ставка агента строится не в деньгах, а в единицах приоритета с учётом «страха перерасхода» "
        "квоты и дефицитности альтернатив владельца: bid(i, a) = w_i·match(i, a) + 0.002·min(s(a), deficit_i) + "
        "r_bonus/√|A_i| − λ_bid·max(0, spent_inst + s(a) − q_inst^eff). Предел одиночных торгов «один ресурс — одна "
        "ставка» наступает при появлении составных пакетных сделок (например, одновременное расселение смежных семей "
        "или перераспределение долей целых подъездов), где требуется обобщение до Contract Net Protocol с рассылкой "
        "объявления составной задачи, сбором встречных предложений (proposals) и выбором комплексного победителя.",
    )

    _add_h2(doc, "3.2. Реализация и параметры")
    _add_p(
        doc,
        "В модуле src/labs/lab1_auction.py реализованы базовая жадная линия (сортировка по убыванию веса статуса и "
        "возрастанию числа строго допустимых квартир с двухпроходным добором) и три раундовых механизма аукциона "
        "(λ_bid = 0.035, бонус редкости 0.25, максимум 1000 раундов): закрытый аукцион первой цены (со стратегическим "
        "занижением ставки агентами в диапазоне 0.84..0.96), аукцион Викри второй цены (правдивые ставки, закрытие "
        "контракта по второй ставке) и открытый английский аукцион с шагом повышения цены Δp = 0.05. Серия запущена "
        "по 10 сидам (42..51), варьирующим порядок выставления лотов и микроразрешение ничьих.",
    )

    _add_h2(doc, "3.3. Эксперимент")
    m1 = r1["methods"]
    g_ev = m1["greedy"]["eval"]
    fp_sm = m1["auction_first_price"]["summary"]
    vk_sm = m1["auction_vickrey"]["summary"]
    en_sm = m1["auction_english"]["summary"]
    _add_table(
        doc,
        "Таблица 3.1 — Сравнение жадной базовой линии и трёх аукционных механизмов (var1, 10 сидов)",
        ["Метод", "Среднее φ", "Медиана", "Ст. откл.", "Полных хотелок", "Откл. от квот, м²", "Сообщений", "Наруш.", "Время, с"],
        [
            [
                "Жадный (базовый)",
                f"{g_ev['fitness']:.2f}",
                f"{g_ev['fitness']:.2f}",
                "0.00",
                f"{g_ev['strict_matches']}",
                f"{g_ev['quota_deviation']:.1f}",
                f"{m1['greedy']['messages_mean']}",
                f"{g_ev['violations']}",
                f"{m1['greedy']['summary']['time_mean_sec']:.4f}",
            ],
            [
                "Аукцион 1-й цены",
                f"{fp_sm['fitness']['mean']:.2f}",
                f"{fp_sm['fitness']['median']:.2f}",
                f"{fp_sm['fitness']['std']:.2f}",
                f"{fp_sm['strict_matches']['mean']:.1f}",
                f"{fp_sm['quota_deviation']['mean']:.1f}",
                f"{m1['auction_first_price']['messages_mean']:.0f}",
                f"{m1['auction_first_price']['summary']['violations_max']}",
                f"{fp_sm['time_mean_sec']:.4f}",
            ],
            [
                "Аукцион Викри (2-я цена)",
                f"{vk_sm['fitness']['mean']:.2f}",
                f"{vk_sm['fitness']['median']:.2f}",
                f"{vk_sm['fitness']['std']:.2f}",
                f"{vk_sm['strict_matches']['mean']:.1f}",
                f"{vk_sm['quota_deviation']['mean']:.1f}",
                f"{m1['auction_vickrey']['messages_mean']:.0f}",
                f"{m1['auction_vickrey']['summary']['violations_max']}",
                f"{vk_sm['time_mean_sec']:.4f}",
            ],
            [
                "Английский аукцион",
                f"{en_sm['fitness']['mean']:.2f}",
                f"{en_sm['fitness']['median']:.2f}",
                f"{en_sm['fitness']['std']:.2f}",
                f"{en_sm['strict_matches']['mean']:.1f}",
                f"{en_sm['quota_deviation']['mean']:.1f}",
                f"{m1['auction_english']['messages_mean']:.0f}",
                f"{m1['auction_english']['summary']['violations_max']}",
                f"{en_sm['time_mean_sec']:.4f}",
            ],
        ],
        col_widths_cm=[3.5, 1.7, 1.6, 1.5, 1.8, 2.0, 1.7, 1.2, 1.5],
        font_pt=10.0,
    )

    # Лог первых раундов Викри для доказательства прозрачности и объяснимости (§8.6)
    log_rows = [
        [
            str(entry["round"]),
            f"Д{entry['building']}-Э{entry['floor']}-{entry['rooms']}к ({entry['area']:.0f}м²)",
            f"вл.{entry['winner_owner']} ({entry['winner_inst']})",
            str(entry["n_bidders"]),
            f"{entry['win_bid']:.3f}",
            f"{entry['pay_price']:.3f}",
        ]
        for entry in m1["auction_vickrey"]["sample_log"][:6]
    ]
    _add_table(
        doc,
        "Таблица 3.2 — Протокол первых 6 раундов аукциона Викри (seed=42, объяснимость выбора)",
        ["Раунд", "Лот (квартира)", "Победитель (институт)", "Претендентов", "Ставка", "Цена 2-й ставки"],
        log_rows,
        col_widths_cm=[1.5, 3.6, 4.0, 2.4, 2.3, 2.7],
        font_pt=10.5,
    )

    # Чувствительность к lambda_bid
    sens_rows = [
        [
            "Викри" if r["auction_type"] == "vickrey" else "1-я цена",
            f"{r['lambda_bid']:.3f}",
            f"{r['fitness_mean']:.2f} ± {r['fitness_std']:.2f}",
            f"{r['strict_mean']:.1f}",
            f"{r['qdev_mean']:.1f}",
            f"{r['unassigned_mean']:.1f}",
        ]
        for r in r1["sensitivity_lambda"]
        if r["auction_type"] == "vickrey"
    ]
    _add_table(
        doc,
        "Таблица 3.3 — Чувствительность аукциона Викри к штрафу перерасхода λ_bid (5 сидов)",
        ["Механизм", "λ_bid", "Целевая ф-я φ ± σ", "Полных хотелок", "Откл. от квот, м²", "Без квартиры"],
        sens_rows,
        col_widths_cm=[2.5, 2.0, 3.5, 2.8, 3.2, 2.5],
        font_pt=10.5,
    )

    _add_figure(
        doc,
        "figures/fig_lab1_auctions.png",
        "Рисунок 3.1 — Динамика отклонения от квот по раундам и чувствительность аукциона к λ_bid (N=256, 385 кв., seeds 42..51)",
    )

    _add_h2(doc, "3.4. Результаты и вывод")
    _add_p(
        doc,
        f"Базовый жадный алгоритм на Варианте 1 удовлетворил {g_ev['strict_matches']} строгих хотелок (уверенно выше "
        f"калибровочного порога ≥ 190 по §18.4) при 0 нарушений за {m1['greedy']['summary']['time_mean_sec']:.4f} с, "
        f"однако допустил перекос квот институтов на {g_ev['quota_deviation']:.1f} м² (итоговая φ = {g_ev['fitness']:.2f}). "
        f"Переход к аукционным механизмам сократил среднее отклонение от квот более чем вдвое: аукцион 1-й цены "
        f"достиг φ = {fp_sm['fitness']['mean']:.2f} ± {fp_sm['fitness']['std']:.2f} (квоты {fp_sm['quota_deviation']['mean']:.1f} м², "
        f"{fp_sm['strict_matches']['mean']:.1f} полных хотелок), а аукцион Викри — φ = {vk_sm['fitness']['mean']:.2f} ± "
        f"{vk_sm['fitness']['std']:.2f} (квоты {vk_sm['quota_deviation']['mean']:.1f} м², {vk_sm['strict_matches']['mean']:.1f} "
        "полных хотелок). Различие между Викри и 1-й ценой находится в пределах разброса (1σ), при этом в Викри "
        "исключена необходимость стратегического занижения ставок (оптимальна правдивая оценка). Английский аукцион "
        f"({en_sm['fitness']['mean']:.2f} ± {en_sm['fitness']['std']:.2f}) потребовал в "
        f"{m1['auction_english']['messages_mean'] / m1['auction_vickrey']['messages_mean']:.1f} раз больше коммуникационных "
        f"сообщений ({m1['auction_english']['messages_mean']:.0f} против {m1['auction_vickrey']['messages_mean']:.0f}), "
        f"подтвердив вывод §8.8 об издержках итеративных торгов. Анализ чувствительности показал оптимум λ_bid ≈ 0.035: "
        "при λ_bid = 0 отключается контроль квот и аукцион деградирует (φ падает ниже жадного до ~154), а при λ_bid ≥ 0.10 "
        "чрезмерный «страх перерасхода» оставляет всё больше претендентов без квартиры. Ограничение аукционов: "
        "последовательные торги без глобального переобмена не способны устранять локальные тупики после закрытия лота.",
    )

    # =========================================================================
    # РАЗДЕЛ 4. ЛАБОРАТОРНАЯ РАБОТА 2
    # =========================================================================
    _add_h1(doc, "4. ЛАБОРАТОРНАЯ РАБОТА 2. ПОИСК С ЗАПРЕТАМИ И ИМИТАЦИЯ ОТЖИГА")

    _add_h2(doc, "4.1. Постановка и допущения")
    _add_p(
        doc,
        "Траекторные метаэвристики стартуют из единой для обоих методов случайной допустимой точки (при одинаковом seed) "
        "и решают проблему локальных максимумов через контролируемое принятие ухудшающих шагов («перескок через яму» §9.3). "
        "Окрестность задана допустимыми переездами одного владельца в свободную квартиру (допустимость сохраняется "
        "внутри каждой итерации, V(x) = 0) и допустимыми парными обменами. Как отмечено в §9.5, полный перебор всех "
        "соседей стоит O(N·K) оценок на итерацию (на полном фонде при 10 000 шагов это свыше 10^8 оценок), поэтому "
        "на полном фонде Tabu Search использует фиксированную выборку из 16 кандидатов за шаг (и дополнительно проверен "
        "при равном с отжигом бюджете 10 000 оценок), а полный перебор O(N·K) выполнен на усечённом фонде (96 владельцев, 165 квартир).",
    )

    _add_h2(doc, "4.2. Реализация и параметры")
    _add_p(
        doc,
        f"Перед запуском проведена калибровка масштаба изменения целевой функции за 1000 случайных шагов (§3.4.6): "
        f"средний модуль скачка составил Δf_mean = {r2['scale_mean_abs_delta']:.4f}. Для Tabu Search проверена длина "
        "списка запретов k ∈ {5, 10, 20} (10 000 итераций, критерий аспирации разрешает табу-ход при побитии глобального "
        "рекорда). Для имитации отжига (SA) исследована полная сетка T0 ∈ {10, 100, 1000} × Δf_mean и α ∈ {0.90, 0.95, 0.99} "
        "при 500 стадиях охлаждения на 10 000 итераций, а также калиброванный оптимум T0 = 1·Δf_mean (§3.4.6) и перегретый "
        "режим T0 = 10^6 (§5.5). При стремлении α → 1 температура практически не снижается, и отжиг остаётся в фазе "
        "блуждания: решение перестаёт направленно улучшаться и колеблется в горячей области без эксплуатации найденного оптимума.",
    )

    _add_h2(doc, "4.3. Эксперимент")
    tabu_rows = [
        [
            f"Tabu (k={row['k']}, 10k итер.)",
            f"{row['summary']['fitness']['mean']:.2f}",
            f"{row['summary']['fitness']['median']:.2f}",
            f"{row['summary']['fitness']['std']:.2f}",
            f"{row['summary']['fitness']['best']:.2f}",
            f"{row['summary']['quota_deviation']['mean']:.1f}",
            f"{row['hit_rate_near_best']:.2f}",
            f"{row['summary']['time_mean_sec']:.3f}",
        ]
        for row in r2["tabu_grid"]
    ]
    teq = r2["tabu_equal_budget_10k"]
    tabu_rows.append(
        [
            "Tabu (k=10, бюджет 10k оценок)",
            f"{teq['fitness']['mean']:.2f}",
            f"{teq['fitness']['median']:.2f}",
            f"{teq['fitness']['std']:.2f}",
            f"{teq['fitness']['best']:.2f}",
            f"{teq['quota_deviation']['mean']:.1f}",
            "—",
            f"{teq['time_mean_sec']:.3f}",
        ]
    )
    sa_sel = [r for r in r2["sa_grid"] if r["label"] in {
        "T0=1x_a=0.99", "T0=10x_a=0.95", "T0=10x_a=0.99", "T0=100x_a=0.90", "T0=100x_a=0.95", "T0=100x_a=0.99",
        "T0=1000x_a=0.95", "T0=1000x_a=0.99", "T0=1e6_hot",
    }]
    sa_rows = [
        [
            f"SA ({row['label']}, T0={row['T0_effective']:.1f})",
            f"{row['summary']['fitness']['mean']:.2f}",
            f"{row['summary']['fitness']['median']:.2f}",
            f"{row['summary']['fitness']['std']:.2f}",
            f"{row['summary']['fitness']['best']:.2f}",
            f"{row['summary']['quota_deviation']['mean']:.1f}",
            f"{row['hit_rate_near_best']:.2f}",
            f"{row['summary']['time_mean_sec']:.3f}",
        ]
        for row in sa_sel
    ]
    _add_table(
        doc,
        "Таблица 4.1 — Результаты Tabu Search и имитации отжига на полном фонде var1 (10 прогонов, seeds 42..51)",
        ["Метод и конфигурация", "Среднее φ", "Медиана", "Ст. откл.", "Лучшее φ", "Откл. квот, м²", "Доля близких к лучш.", "Время, с"],
        tabu_rows + sa_rows,
        col_widths_cm=[4.7, 1.6, 1.6, 1.5, 1.6, 1.9, 1.9, 1.7],
        font_pt=9.5,
    )

    tr_demo = r2.get("truncated_demo", {})
    if tr_demo:
        tr_t = tr_demo["tabu_full_neighborhood_150iters"]["summary"]
        tr_s = tr_demo["sa_10000iters"]["summary"]
        _add_table(
            doc,
            "Таблица 4.2 — Демонстрация полного перебора O(N·K) в Tabu на усечённом фонде (96 владельцев, 5 прогонов)",
            ["Алгоритм на усечённом фонде", "Среднее φ", "Ст. откл.", "Лучшее φ", "Откл. квот, м²", "Время, с"],
            [
                [
                    f"Tabu k=10 (полный перебор, 150 итер., ~{tr_demo['tabu_full_neighborhood_150iters']['evals_mean']} оц.)",
                    f"{tr_t['fitness']['mean']:.2f}",
                    f"{tr_t['fitness']['std']:.2f}",
                    f"{tr_t['fitness']['best']:.2f}",
                    f"{tr_t['quota_deviation']['mean']:.1f}",
                    f"{tr_t['time_mean_sec']:.3f}",
                ],
                [
                    "SA (T0=1×Δf, α=0.99, 10 000 оц.)",
                    f"{tr_s['fitness']['mean']:.2f}",
                    f"{tr_s['fitness']['std']:.2f}",
                    f"{tr_s['fitness']['best']:.2f}",
                    f"{tr_s['quota_deviation']['mean']:.1f}",
                    f"{tr_s['time_mean_sec']:.3f}",
                ],
            ],
            col_widths_cm=[6.5, 2.0, 1.8, 2.0, 2.4, 1.8],
            font_pt=10.0,
        )

    _add_figure(
        doc,
        "figures/fig_lab2_convergence.png",
        f"Рисунок 4.1 — Сходимость Tabu (k=10) и SA при бюджете 10 000 оценок и влияние температурных режимов (var1, seeds 42..51, Δf={r2['scale_mean_abs_delta']:.3f})",
    )

    _add_h2(doc, "4.4. Результаты и вывод")
    best_t5 = next(x for x in r2["tabu_grid"] if x["k"] == 5)["summary"]
    best_t10 = next(x for x in r2["tabu_grid"] if x["k"] == 10)["summary"]
    best_sa = next(x for x in r2["sa_grid"] if x["label"] == "T0=1x_a=0.99")["summary"]
    hot_sa = next(x for x in r2["sa_grid"] if x["label"] == "T0=1e6_hot")["summary"]
    undercool_sa = next(x for x in r2["sa_grid"] if x["label"] == "T0=1000x_a=0.99")["summary"]
    _add_p(
        doc,
        f"При строго равном бюджете 10 000 оценок имитация отжига (T0=1×Δf, α=0.99) превосходит Tabu Search: "
        f"{best_sa['fitness']['mean']:.2f} ± {best_sa['fitness']['std']:.2f} (медиана {best_sa['fitness']['median']:.2f}) "
        f"против {teq['fitness']['mean']:.2f} ± {teq['fitness']['std']:.2f} (медиана {teq['fitness']['median']:.2f}), "
        "поскольку каждая итерация Tabu тратит 16 оценок на просмотр окрестности и за 10 000 оценок алгоритм успевает "
        "сделать лишь 625 переходов (рис. 4.1, слева). На длинной же траектории в 10 000 итераций (160 001 оценка) "
        f"Tabu Search (k=5) выходит вперёд с результатом {best_t5['fitness']['mean']:.2f} ± {best_t5['fitness']['std']:.2f} "
        f"(при k=10 рекорд достигает {best_t10['fitness']['best']:.2f}, отклонение от квот снижается до "
        f"{best_t10['quota_deviation']['mean']:.1f} м²), затрачивая {best_t5['time_mean_sec']:.2f} с против "
        f"{best_sa['time_mean_sec']:.2f} с у отжига. Эксперимент подтверждает правило §3.4.6: отжиг оптимален при "
        f"T0 порядка среднего прироста (1×Δf ≈ {r2['scale_mean_abs_delta']:.2f}, α=0.99), тогда как высокое T0 = 1000×Δf "
        f"при медленном α = 0.99 не успевает остыть ({undercool_sa['fitness']['mean']:.2f} ± {undercool_sa['fitness']['std']:.2f}), "
        f"а перегретый режим T0 = 10^6 вырождается в случайное блуждание ({hot_sa['fitness']['mean']:.2f} ± "
        f"{hot_sa['fitness']['std']:.2f}, значительно уступающее даже жадному старту). На усечённом фонде полный "
        "перебор окрестности O(N·K) за 150 шагов подтверждает работоспособность, но на полном фонде N=256 требует "
        "ограничения списка кандидатов.",
    )

    # =========================================================================
    # РАЗДЕЛ 5. ЛАБОРАТОРНАЯ РАБОТА 3
    # =========================================================================
    _add_h1(doc, "5. ЛАБОРАТОРНАЯ РАБОТА 3. МОДИФИКАЦИИ ГЕНЕТИЧЕСКОГО АЛГОРИТМА")

    _add_h2(doc, "5.1. Постановка и допущения")
    _add_p(
        doc,
        "В ЛР 3 применяется популяционный глобальный поиск с позиционным кодированием (§10.3–10.4): каждый ген "
        "хромосомы жёстко закреплён за конкретным владельцем, поэтому мутация превращается в осмысленный переезд или "
        "обмен одного сотрудника и не разрушает привязку «человек ↔ квартира». Позиции упорядочены по весу статуса и "
        "комнатности. Разработано скрещивание по границе матрицы квартир (разрез между этажами/подъездами: верхняя "
        "часть матрицы берётся от первого родителя, нижняя — от второго с бесконфликтным заполнением границы), "
        "сохраняющее 100% допустимость в отличие от наивного одноточечного разреза, порождающего дубли квартир.",
    )

    _add_h2(doc, "5.2. Реализация и параметры")
    _add_p(
        doc,
        "В модуле src/labs/lab3_genetic.py реализован турнирный отбор (k=3), элитизм, матричный кроссовер, "
        "позиционная мутация с сохранением допустимости, самоадаптация p_m (+20% при застое средней популяции за 6 "
        "поколений, §3.5.6), адаптивный штраф μ (§10.5) и недарвиновская «генетическая память» — пул лучших уникальных "
        "особей (размер 6), периодически подмешиваемый в популяцию для защиты от потери удачных «скелетов». Проведены "
        "четыре серии экспериментов 3A-1..3A-4 (по 10 прогонов на каждую конфигурацию) и финальная проверка лучшей хромосомы оракулом.",
    )

    _add_h2(doc, "5.3. Эксперимент")
    rows_3a123 = []
    for item in r3["exp_3a1_pop_size"]:
        sm = item["summary"]
        rows_3a123.append([
            f"3A-1: {item['config_name']} (150 пок.)",
            f"{sm['fitness']['mean']:.2f} ± {sm['fitness']['std']:.2f}",
            f"{sm['strict_matches']['mean']:.1f}",
            f"{sm['quota_deviation']['mean']:.1f}",
            f"{sm['convergence_gen_mean']:.0f}",
            f"{sm['feasible_ratio_mean']*100:.0f}%",
            f"{sm['time_mean_sec']:.2f}",
        ])
    for item in r3["exp_3a2_operators"]:
        sm = item["summary"]
        rows_3a123.append([
            f"3A-2: {item['config_name']} (200 пок.)",
            f"{sm['fitness']['mean']:.2f} ± {sm['fitness']['std']:.2f}",
            f"{sm['strict_matches']['mean']:.1f}",
            f"{sm['quota_deviation']['mean']:.1f}",
            f"{sm['convergence_gen_mean']:.0f}",
            f"{sm['feasible_ratio_mean']*100:.0f}%",
            f"{sm['time_mean_sec']:.2f}",
        ])
    for item in r3["exp_3a3_elitism"]:
        sm = item["summary"]
        rows_3a123.append([
            f"3A-3: {item['config_name']} (200 пок.)",
            f"{sm['fitness']['mean']:.2f} ± {sm['fitness']['std']:.2f}",
            f"{sm['strict_matches']['mean']:.1f}",
            f"{sm['quota_deviation']['mean']:.1f}",
            f"{sm['convergence_gen_mean']:.0f}",
            f"{sm['feasible_ratio_mean']*100:.0f}%",
            f"{sm['time_mean_sec']:.2f}",
        ])
    _add_table(
        doc,
        "Таблица 5.1 — Эксперименты 3A-1..3A-3: размер популяции, вероятности операторов и элитизм (10 прогонов)",
        ["Эксперимент / параметры", "Среднее φ ± σ", "Хотелок", "Откл. квот, м²", "Сход., пок.", "Допустимых", "Время, с"],
        rows_3a123,
        col_widths_cm=[4.8, 2.7, 1.7, 2.2, 1.8, 1.8, 1.5],
        font_pt=9.5,
    )

    label_3a4 = {
        "base_no_memory": "Базовый ГА (матричный разрез, без памяти)",
        "genetic_memory": "ГА + генетическая память (пул=6)",
        "memory+adapt_pm": "ГА + память + самоадаптация p_m",
        "memory+adapt_mu": "ГА + память + адаптивный штраф μ",
        "ablation_no_elitism": "Абляция: без элитизма (0%)",
        "ablation_no_crossover": "Абляция: без кроссовера (p_c=0)",
        "naive_single_point": "Наивный 1-точ. кроссовер (без ремонта)",
    }
    rows_3a4 = []
    for item in r3["exp_3a4_memory_ablation"]:
        sm = item["summary"]
        rows_3a4.append([
            label_3a4.get(item["config_name"], item["config_name"]),
            f"{sm['fitness']['mean']:.2f} ± {sm['fitness']['std']:.2f}",
            f"{sm['fitness']['median']:.2f}",
            f"{sm['strict_matches']['mean']:.1f}",
            f"{sm['quota_deviation']['mean']:.1f}",
            f"{sm['violations_max']}",
            f"{sm['feasible_ratio_mean']*100:.0f}%",
            f"{sm['time_mean_sec']:.2f}",
        ])
    _add_table(
        doc,
        "Таблица 5.2 — Эксперимент 3A-4 и абляция механизмов ГА при бюджете 20 000 оценок (pop=60, 333 пок., 10 прогонов)",
        ["Модификация ГА", "Среднее φ ± σ", "Медиана", "Хотелок", "Откл. квот, м²", "Макс. наруш.", "Допуст. поп.", "Время, с"],
        rows_3a4,
        col_widths_cm=[4.7, 2.5, 1.6, 1.6, 2.0, 1.4, 1.4, 1.3],
        font_pt=9.5,
    )

    _add_figure(
        doc,
        "figures/fig_lab3_ga_dynamics.png",
        "Рисунок 5.1 — Динамика лучшей и средней приспособленности и разнообразия популяции (pop=60, gen=333, pm=0.01, pc=0.85, 10 прогонов)",
    )

    _add_h2(doc, "5.4. Результаты и вывод")
    ga_mem = next(x for x in r3["exp_3a4_memory_ablation"] if x["config_name"] == "genetic_memory")["summary"]
    ga_base = next(x for x in r3["exp_3a4_memory_ablation"] if x["config_name"] == "base_no_memory")["summary"]
    ga_noel = next(x for x in r3["exp_3a4_memory_ablation"] if x["config_name"] == "ablation_no_elitism")["summary"]
    ga_naive = next(x for x in r3["exp_3a4_memory_ablation"] if x["config_name"] == "naive_single_point")["summary"]
    _add_p(
        doc,
        f"Генетическая память улучшает итоговую приспособленность с {ga_base['fitness']['mean']:.2f} ± {ga_base['fitness']['std']:.2f} "
        f"до {ga_mem['fitness']['mean']:.2f} ± {ga_mem['fitness']['std']:.2f} (строгих хотелок {ga_mem['strict_matches']['mean']:.1f}, "
        f"отклонение от квот снижено до {ga_mem['quota_deviation']['mean']:.1f} м² при 100% допустимости всей финальной популяции "
        "и 0 нарушений на валидации оракулом). При этом адаптивный штраф μ совпал с базовой версией с памятью (179.59), "
        "так как матричный разрез и допустимая мутация удерживают долю нарушений на уровне 0% на всём протяжении эволюции "
        "и эскалация штрафа не требуется. Отключение элитизма обрушивает результат до "
        f"{ga_noel['fitness']['mean']:.2f} ± {ga_noel['fitness']['std']:.2f}: лучшие комбинации вымываются шумом мутаций. "
        f"Наивный одноточечный кроссовер без учёта границ матрицы даёт лишь {ga_naive['feasible_ratio_mean']*100:.0f}% допустимых "
        f"особей в финальной популяции и проседает до {ga_naive['fitness']['mean']:.2f} (дубли квартир съедают прогресс, рис. 5.1). "
        "Из сетки 3A-2 видно, что рост p_m с 0.01 до 0.15 разрушает накопленные блоки и снижает качество (до 152.8); "
        "p_m = 0.01, p_c = 0.85 и элитизм 5% оптимальны. Ограничение: без локальной доводки в конце эволюции ГА тратит "
        "десятки поколений на мелкую подстройку последних квадратных метров квот.",
    )

    # =========================================================================
    # РАЗДЕЛ 6. ЛАБОРАТОРНАЯ РАБОТА 4
    # =========================================================================
    _add_h1(doc, "6. ЛАБОРАТОРНАЯ РАБОТА 4. РОЕВЫЕ АЛГОРИТМЫ МНОГОМЕРНОЙ ОПТИМИЗАЦИИ")

    _add_h2(doc, "6.1. Постановка и допущения")
    _add_p(
        doc,
        "Роевые методы ориентированы на непрерывные пространства, поэтому исследование разделено на два этапа (§11.3–11.5): "
        "(1) эталонная проверка сходимости на 10-мерных функциях Sphere, Rastrigin и Rosenbrock (минимум 0, проверено "
        "юнит-тестами f_sphere(0)=0, f_rastrigin(0)=0, f_rosenbrock(1)=0); (2) «свёрнутая» задача о квартирах — поиск "
        "5D-вектора непрерывных метапараметров θ = (λ_over, λ_under, w_scale, rarity_w, drop_thr) конструктивного решателя "
        "для максимизации φ(θ).",
    )

    _add_h2(doc, "6.2. Реализация и параметры")
    _add_p(
        doc,
        "Все алгоритмы реализованы самостоятельно на чистом numpy в едином интерфейсе Problem / Swarm (§11.4, без сторонних "
        "библиотек): канонический PSO (ω: 0.9 → 0.4, c1 = c2 = 2.0, v_max = 0.2(ub−lb)), кольцевой PSO-Ring (§3.6.7, "
        "притяжение к локальному лидеру в кольце из 3 соседей), упрощённый непрерывный ACO (дискретизация каждой оси "
        "на K = 50 уровней феромона с испарением ρ = 0.08), алгоритм серых волков GWO (три лидера α, β, δ; a: 2 → 0) и "
        "гравитационный поиск GSA (G0 = 100, β = 20, активные тяжёлые массы K_best). На бенчмарках: pop = 30, 10 000 "
        "итераций, ровно 300 030 (для ACO 300 000) вызовов f на прогон, 30 прогонов на пару. На свёрнутой задаче о "
        "квартирах: pop = 20, 60 итераций (1 200 оценок конструктора), 10 прогонов.",
    )

    _add_h2(doc, "6.3. Эксперимент")
    bench_rows = []
    for row in r4["benchmarks"]:
        bench_rows.append([
            row["algorithm"],
            row["function"],
            f"{row['mean']:.3e}",
            f"{row['median']:.3e}",
            f"{row['std']:.3e}",
            f"{row['success_1e4']*100:.0f}%",
            f"{row['time_mean_sec']:.3f}",
        ])
    _add_table(
        doc,
        "Таблица 6.1 — Бенчмарк роевых алгоритмов (d=10, pop=30, iters=10 000, число вызовов f = 300 030, 30 прогонов)",
        ["Алгоритм", "Функция", "Среднее f", "Медиана", "Ст. откл.", "Доля f ≤ 10^-4", "Время, с"],
        bench_rows,
        col_widths_cm=[2.3, 2.5, 2.6, 2.6, 2.5, 2.3, 1.7],
        font_pt=9.5,
    )
    _add_p(
        doc,
        "Примечание: число вызовов целевой функции в одном прогоне для PSO, PSO-Ring, GWO и GSA составило 300 030, "
        "для ACO — 300 000 (при равном числе итераций 10 000 и размере роя 30).",
        size=12.0,
        italic=True,
    )

    _add_figure(
        doc,
        "figures/fig_lab4_benchmarks.png",
        "Рисунок 6.1 — Кривые сходимости роевых алгоритмов в логарифмической шкале (d=10, pop=30, 10 000 итер., 30 прогонов)",
    )

    fold_rows = []
    for row in r4["folded_apartments"]:
        sm = row["summary"]
        th = ", ".join(f"{v:.3f}" for v in row["best_theta"])
        fold_rows.append([
            row["algorithm"],
            f"{sm['fitness']['mean']:.2f} ± {sm['fitness']['std']:.2f}",
            f"{sm['fitness']['best']:.2f}",
            f"{sm['strict_matches']['mean']:.1f}",
            f"{sm['quota_deviation']['mean']:.1f}",
            f"[{th}]",
            f"{sm['time_mean_sec']:.2f}",
        ])
    _add_table(
        doc,
        "Таблица 6.2 — Свёрнутая 5D-задача подбора метапараметров конструктивного решателя (var1, 10 прогонов, 1200 оценок)",
        ["Алгоритм", "Среднее φ ± σ", "Лучшее φ", "Хотелок", "Откл. квот, м²", "Лучший вектор θ*", "Время, с"],
        fold_rows,
        col_widths_cm=[2.1, 2.6, 1.6, 1.6, 2.0, 5.1, 1.5],
        font_pt=9.0,
    )

    _add_figure(
        doc,
        "figures/fig_lab4_folded.png",
        "Рисунок 6.2 — Сходимость роевых алгоритмов на свёрнутой 5D-задаче о квартирах (pop=20, 60 итер., 10 прогонов)",
    )

    _add_h2(doc, "6.4. Результаты и вывод")
    pso_fold = next(x for x in r4["folded_apartments"] if x["algorithm"] == "PSO")["summary"]
    gwo_fold = next(x for x in r4["folded_apartments"] if x["algorithm"] == "GWO")["summary"]
    _add_p(
        doc,
        "На выпуклой функции Sphere глобальный PSO сходится до ~7.2×10^-252, PSO-Ring до ~9.4×10^-132, GSA до ~1.2×10^-18, "
        "а GWO достигает 0 (доля успеха f ≤ 10^-4 равна 100%). На многомодальной Rastrigin при 10 000 итераций и плавном "
        "убывании инерции (0.9 → 0.4) глобальный PSO (среднее 0.663, 50% попаданий ≤ 10^-4) превосходит кольцевой "
        "PSO-Ring (среднее 1.625, 20% успеха), поскольку за 10 000 шагов кольцевая диффузия сходится медленнее; напротив, "
        "в узком изогнутом «овраге» Rosenbrock кольцевая топология PSO-Ring (0.906 ± 0.498) уверенно побеждает глобальный "
        "PSO (1.499 ± 0.777), а абсолютным лидером выступает гравитационный GSA (4.83×10^-4 ± 1.11×10^-4) за счёт "
        "направленного притяжения к K_best тяжёлым массам. Упрощённый ACO (K=50) на всех бенчмарках упирается в предел "
        "дискретной сетки (~5.3×10^-2 на Sphere), а оператор GWO со смещением к нулю идеален на центрированных тестах, "
        "но проигрывает (5.74) на нецентрированной функции Rosenbrock. В свёрнутой задаче о квартирах роевой 5D-тюнинг "
        f"поднимает конструктор с 166.17 до {pso_fold['fitness']['mean']:.2f} ± {pso_fold['fitness']['std']:.2f} (PSO) и "
        f"{gwo_fold['fitness']['mean']:.2f} ± {gwo_fold['fitness']['std']:.2f} (GWO, PSO-Ring, ACO) при 3.6-кратном "
        "снижении перекоса квот (до ~137 м²); после подбора θ* сам решатель работает за ~5 миллисекунд.",
    )

    # =========================================================================
    # РАЗДЕЛ 7. ЛАБОРАТОРНАЯ РАБОТА 5
    # =========================================================================
    _add_h1(doc, "7. ЛАБОРАТОРНАЯ РАБОТА 5. ЛОКАЛЬНЫЙ ПОИСК В ГИБРИДНЫХ ПОДХОДАХ")

    _add_h2(doc, "7.1. Постановка и допущения")
    _add_p(
        doc,
        "Глобальные алгоритмы эффективно локализуют область хороших решений, но останавливаются в нескольких шагах "
        "от локального оптимума. В ЛР 5 локальный спуск по дискретной допустимой окрестности (переезд в свободную квартиру, "
        "парный обмен между владельцами, а для VNS также 3-сторонняя циклическая ротация) применяется как пост-шлифовка "
        "решений SA (ЛР 2) и ГА (ЛР 3), а также встраивается внутрь эволюционного цикла ГА.",
    )

    _add_h2(doc, "7.2. Реализация и параметры")
    _add_p(
        doc,
        "Реализованы четыре стратегии локального поиска в src/labs/lab5_local_search.py: жадный спуск (Best Improvement), "
        "первый лучший (First Improvement), стохастический спуск (Stochastic) и поиск с переменной окрестностью (VNS: "
        "N1 сдвиг → N2 парный обмен → N3 3-цикл). Всюду жёстко сохраняется допустимость (0 ухудшений и 0 нарушений "
        "при проверке оракулом) и раздельно замеряется чистое время вычисления Δf и время генерации/обхода окрестности "
        "(§3.7.7). Схемы гибридизации ГА сравниваются при равном общем бюджете ≤ 20 000 оценок: чистый ГА (none), "
        "пост-обработка (post), memetic каждые 100 поколений и реактивный VNS при стагнации 25 поколений (§12.5).",
    )

    _add_h2(doc, "7.3. Эксперимент")
    pol_rows = []
    for row in r5["polish_comparisons"]:
        pol_rows.append([
            f"{row['source']} + {row['strategy']}",
            f"{row['f_before_mean']:.2f}",
            f"{row['f_after_mean']:.2f}",
            f"+{row['gain_mean']:.2f} ± {row['gain_std']:.2f}",
            f"{row['improvements_mean']:.1f}",
            f"{row['worsening_total']}",
            f"{row['eval_time_mean_sec']*1000:.1f} / {row['search_time_mean_sec']*1000:.1f}",
            f"{row['summary']['quota_deviation']['mean']:.1f}",
        ])
    _add_table(
        doc,
        "Таблица 7.1 — Локальное уточнение лучших решений из ЛР 2 (SA) и ЛР 3 (ГА) (бюджет 15 000 оц., 10 прогонов)",
        ["База + стратегия ЛП", "φ до", "φ после", "Прирост Δφ ± σ", "Шагов улучш.", "Ухудш.", "t_оц / t_поиска, мс", "Откл. квот, м²"],
        pol_rows,
        col_widths_cm=[3.6, 1.5, 1.5, 2.6, 1.7, 1.3, 2.5, 1.8],
        font_pt=9.5,
    )

    hyb_labels = {
        "none_stochastic": "Чистый ГА (без ЛП)",
        "post_stochastic": "ГА + ЛП в конце (post)",
        "memetic_stochastic": "Memetic ГА (каждые 100 пок.)",
        "vns_stagnation_vns": "ГА + реактивный VNS при стагнации",
    }
    hyb_rows = []
    for row in r5["hybrid_schemes"]:
        sm = row["summary"]
        hyb_rows.append([
            hyb_labels.get(row["scheme"], row["scheme"]),
            f"{sm['fitness']['mean']:.2f} ± {sm['fitness']['std']:.2f}",
            f"{sm['fitness']['median']:.2f}",
            f"{sm['strict_matches']['mean']:.1f}",
            f"{sm['quota_deviation']['mean']:.1f}",
            f"{row['ls_calls_mean']:.1f} / {row['ls_improvements_mean']:.1f}",
            f"{sm['time_mean_sec']:.2f}",
        ])
    _add_table(
        doc,
        "Таблица 7.2 — Сравнение схем гибридизации ГА + ЛП при общем бюджете ≤ 20 000 оценок (10 прогонов)",
        ["Схема гибридизации", "Среднее φ ± σ", "Медиана", "Хотелок", "Откл. квот, м²", "Вызовов / улучш. ЛП", "Время, с"],
        hyb_rows,
        col_widths_cm=[4.6, 2.6, 1.6, 1.6, 2.0, 2.5, 1.6],
        font_pt=9.5,
    )

    _add_figure(
        doc,
        "figures/fig_lab5_hybrids.png",
        "Рисунок 7.1 — Эффективность стратегий локального уточнения (прирост φ и структура времени) и гибридных схем ГА (10 прогонов)",
    )

    _add_h2(doc, "7.4. Результаты и вывод")
    ga_st = next(x for x in r5["polish_comparisons"] if x["source"] == "GA" and x["strategy"] == "stochastic")
    ga_fi = next(x for x in r5["polish_comparisons"] if x["source"] == "GA" and x["strategy"] == "first")
    ga_be = next(x for x in r5["polish_comparisons"] if x["source"] == "GA" and x["strategy"] == "best")
    ga_vn = next(x for x in r5["polish_comparisons"] if x["source"] == "GA" and x["strategy"] == "vns")
    hyb_mem = next(x for x in r5["hybrid_schemes"] if x["mode"] == "memetic")["summary"]
    hyb_post = next(x for x in r5["hybrid_schemes"] if x["mode"] == "post")["summary"]
    hyb_vns = next(x for x in r5["hybrid_schemes"] if x["mode"] == "vns_stagnation")["summary"]
    hyb_none = next(x for x in r5["hybrid_schemes"] if x["mode"] == "none")["summary"]
    _add_p(
        doc,
        f"На большой комбинаторной окрестности (N=256) полный жадный спуск (Best Improvement) тратит все 15 000 оценок "
        f"на просмотр соседей ради 1 шага и даёт прирост лишь +{ga_be['gain_mean']:.2f} после ГА. Напротив, "
        f"стохастический спуск делает {ga_st['improvements_mean']:.1f} улучшающих шагов и поднимает решение ГА на "
        f"+{ga_st['gain_mean']:.2f} до {ga_st['f_after_mean']:.2f} (квоты {ga_st['summary']['quota_deviation']['mean']:.1f} м²), "
        f"а First Improvement и VNS достигают +{ga_fi['gain_mean']:.2f} и +{ga_vn['gain_mean']:.2f} всего за "
        f"~{(ga_fi['eval_time_mean_sec']+ga_fi['search_time_mean_sec'])*1000:.0f}–{(ga_vn['eval_time_mean_sec']+ga_vn['search_time_mean_sec'])*1000:.0f} мс "
        "(в 5–8 раз быстрее Stochastic за счёт пакетного обхода списков свободных квартир при 0 ухудшений). В сравнении "
        f"гибридных схем ГА при равном бюджете ≤ 20 000 оценок лидирует периодическая memetic-схема (каждые 100 поколений): "
        f"{hyb_mem['fitness']['mean']:.2f} ± {hyb_mem['fitness']['std']:.2f} (квоты {hyb_mem['quota_deviation']['mean']:.1f} м², "
        f"время {hyb_mem['time_mean_sec']:.2f} с), обгоняя как финальную шлифовку post ({hyb_post['fitness']['mean']:.2f}), "
        f"так и реактивный VNS ({hyb_vns['fitness']['mean']:.2f}) и чистый ГА ({hyb_none['fitness']['mean']:.2f}), поскольку "
        "инжекция улучшенных решений обогащает строительные блоки кроссовера.",
    )

    # =========================================================================
    # РАЗДЕЛ 8. ЛАБОРАТОРНАЯ РАБОТА 6
    # =========================================================================
    _add_h1(doc, "8. ЛАБОРАТОРНАЯ РАБОТА 6. ГИПЕРЭВРИСТИКА И МУЛЬТИАГЕНТНЫЙ КОНВЕЙЕР")

    _add_h2(doc, "8.1. Постановка и допущения")
    _add_p(
        doc,
        "Гиперэвристика выбора (selection hyper-heuristic, §13.1–13.4) выступает верхнеуровневым «дирижёром» над пулом "
        "уже созданных низкоуровневых эвристик: greedy, tabu, sa, ga, local_search. В отличие от статического портфеля "
        "решателей без обратной связи, арбитр на каждом раунде (через каждые 50 оценок в рамках общего бюджета 20 000) "
        "наблюдает реальный прирост Δf и перераспределяет оставшийся бюджет в пользу наиболее результативных на текущей "
        "фазе поиска алгоритмов. Это прямой дискретный аналог многоагентной координации с арбитром (§3.8.8 и Прил. 7).",
    )

    _add_h2(doc, "8.2. Реализация и параметры")
    _add_p(
        doc,
        "В модуле src/labs/lab6_hyperheuristic.py реализованы три политики арбитра: (1) канонический UCB1 по приросту "
        "φ (средний нормированный прирост + c·√(2 ln t / n_i) при c = 0.04); (2) выбор по скорости недавнего прироста "
        "(скользящее окно 15 раундов + 10% ε-исследование); (3) равномерный портфель без обратной связи (round-robin). "
        "Бюджет арбитра и бюджет самих эвристик замеряются раздельно. Критическая ошибка новичка (§13.9) — оценивать "
        "абсолютное значение φ вместо прироста Δφ — устранена: награда начисляется строго за реальный прирост над рекордом.",
    )

    _add_h2(doc, "8.3. Эксперимент")
    ucb_pol = next(p for p in r6["policies"] if p["policy"] == "ucb")
    rate_pol = next(p for p in r6["policies"] if p["policy"] == "rate_greedy")
    unif_pol = next(p for p in r6["policies"] if p["policy"] == "uniform")

    b_rows = [
        [
            row["heuristic"],
            f"{row['calls_mean']:.1f}",
            f"{row['budget_mean']:.0f}",
            f"{row['budget_share_pct']:.1f}%",
            f"+{row['gain_mean']:.3f}",
        ]
        for row in ucb_pol["budget_table"]
    ]
    _add_table(
        doc,
        "Таблица 8.1 — Распределение бюджета 20 000 оценок UCB-арбитром (c=0.04, окно 50, среднее по 10 прогонам)",
        ["Эвристика", "Среднее число вызовов", "Выделено оценок", "Доля бюджета", "Суммарный прирост φ"],
        b_rows,
        col_widths_cm=[3.5, 3.3, 3.2, 3.0, 3.5],
        font_pt=10.5,
    )

    sens_u_rows = [
        [
            f"UCB (c={row['ucb_c']:.3f}, 20k)",
            f"{row['summary']['fitness']['mean']:.2f} ± {row['summary']['fitness']['std']:.2f}",
            f"{row['summary']['quota_deviation']['mean']:.1f}",
            f"{row['summary']['time_mean_sec']:.2f}",
        ]
        for row in r6["ucb_sensitivity"]
    ]
    sh_sm = r6["short_budget_demo"]
    sens_u_rows.append([
        "UCB при коротком бюджете (500 оц. = 10 раундов)",
        f"{sh_sm['fitness']['mean']:.2f} ± {sh_sm['fitness']['std']:.2f}",
        f"{sh_sm['quota_deviation']['mean']:.1f}",
        f"{sh_sm['time_mean_sec']:.2f}",
    ])
    _add_table(
        doc,
        "Таблица 8.2 — Чувствительность UCB к коэффициенту исследования c и поведение на коротком бюджете",
        ["Конфигурация UCB", "Среднее φ ± σ", "Откл. от квот, м²", "Время, с"],
        sens_u_rows,
        col_widths_cm=[7.0, 3.5, 3.2, 2.8],
        font_pt=10.0,
    )

    _add_figure(
        doc,
        "figures/fig_lab6_hyperheuristic.png",
        "Рисунок 8.1 — Траектория выбора эвристик UCB-арбитром и сравнение политик на серии 10 прогонов (бюджет 20 000)",
    )

    _add_h2(doc, "8.4. Результаты и вывод")
    ucb_sm = ucb_pol["summary"]
    unif_sm = unif_pol["summary"]
    rate_sm = rate_pol["summary"]
    _add_p(
        doc,
        f"UCB-арбитр достигает среднего значения φ = {ucb_sm['fitness']['mean']:.2f} ± {ucb_sm['fitness']['std']:.2f} "
        f"(лучшее {ucb_sm['fitness']['best']:.2f}, отклонение от квот {ucb_sm['quota_deviation']['mean']:.1f} м², "
        f"время работы {ucb_sm['time_mean_sec']:.2f} с, из которых накладные расходы самого арбитра составили лишь "
        f"{ucb_pol['arbiter_time_mean_sec']*1000:.1f} мс — около 0.2%). Как видно из табл. 8.1 и рис. 8.1, арбитр "
        "автоматически воспроизвёл оптимальную двухфазную стратегию: на старте мгновенно использовал жадный проход "
        "(0.4% бюджета, скачок +191.1 от случайного фона), а затем перебросил 85.6% бюджета на Tabu (63.2%, +12.7) "
        "и локальный поиск (22.4%, +3.86), отводя SA и ГА соответственно 9.2% и 4.8%. Это позволило превзойти как "
        f"равномерный портфель без обратной связи ({unif_sm['fitness']['mean']:.2f} ± {unif_sm['fitness']['std']:.2f}, "
        f"причём UCB в {unif_sm['time_mean_sec']/ucb_sm['time_mean_sec']:.1f} раза быстрее: 1.15 с против 2.82 с!), так и "
        f"любой одиночный метод при том же бюджете 20 000 оценок. При коротком бюджете 500 оценок (10 раундов) арбитр "
        f"получает лишь {sh_sm['fitness']['mean']:.2f} ± {sh_sm['fitness']['std']:.2f}, подтверждая §13.4 о необходимости "
        "достаточной длины серии для обучения бандита.",
    )

    # =========================================================================
    # РАЗДЕЛ 9. СВОДНЫЙ АНАЛИЗ (§9 — не менее 2 стр.)
    # =========================================================================
    _add_h1(doc, "9. СВОДНЫЙ АНАЛИЗ")

    _add_h2(doc, "9.1. Сводная таблица всех методов курса на одних данных (var1.json)")
    _add_p(
        doc,
        f"Все методы прогнаны на одном и том же файле данных data/var1.json (SHA-256: {sha_main[:16]}...) с одинаковыми "
        "сидами серии 42..51 (10 прогонов для стохастических методов) и унифицированным оракулом проверки ограничений. "
        "Для всех метаэвристик, гибридов и гиперэвристик выделен равный бюджет 20 000 оценок целевой функции.",
    )

    sec9_rows = []
    for row in r6["summary_section9"]:
        sm = row["summary"]
        sec9_rows.append([
            row["method"],
            row["budget"],
            f"{sm['fitness']['mean']:.2f}",
            f"{sm['fitness']['median']:.2f}",
            f"{sm['fitness']['std']:.2f}",
            f"{sm['fitness']['best']:.2f}",
            f"{sm['strict_matches']['mean']:.1f}",
            f"{sm['quota_deviation']['mean']:.1f}",
            f"{sm['violations_max']}",
            f"{sm['time_mean_sec']:.3f}",
        ])
    _add_table(
        doc,
        "Таблица 9.1 — Сводное сравнение всех методов курса на Варианте 1 (10 прогонов, seeds 42..51)",
        ["Метод", "Бюджет", "Среднее φ", "Медиана", "Ст. откл.", "Лучшее", "Хотелок", "Квоты, м²", "Наруш.", "Время, с"],
        sec9_rows,
        col_widths_cm=[3.9, 1.9, 1.4, 1.3, 1.2, 1.3, 1.3, 1.5, 1.1, 1.6],
        font_pt=8.8,
    )

    _add_figure(
        doc,
        "figures/fig_sec9_summary.png",
        "Рисунок 9.1 — Итоговое сопоставление «качество φ — справедливость квот — время» по всем методам на var1",
    )

    _add_h2(doc, "9.2. Что даёт каждый метод сверх базового («цена качества»)")
    _add_p(
        doc,
        "Сводная таблица количественно демонстрирует кривую «цена качества» на задаче распределения жилья:",
    )
    _add_bullet(
        doc,
        "Базовый жадный алгоритм (φ = 166.17; 0.003 с): ",
        "обеспечивает мгновенную точку отсчёта и максимум строгих совпадений (237), но полностью игнорирует "
        "справедливость между институтами (отклонение от квот 502.7 м²).",
    )
    _add_bullet(
        doc,
        "Аукционный подход — 1-я цена и Викри (φ = 176.77–178.10; 0.015 с): ",
        "за 15 миллисекунд снижает дисбаланс квот более чем вдвое (до 228.7–254.6 м²) и даёт пошагово объяснимый "
        "протокол торгов между децентрализованными агентами.",
    )
    _add_bullet(
        doc,
        "Траекторные метаэвристики при равных 20 000 оценках (SA: φ = 183.08 ± 1.11 за 0.19 с; Tabu: φ = 171.16 ± 3.65): ",
        "имитация отжига при калиброванной T0=1·Δf, α=0.99 радикально снижает отклонение от квот до 21.8 м² (в 23 раза "
        "лучше базового жадного!) при 225.8 строгих хотелках; Tabu с 16 кандидатами на шаг при бюджете 20k успевает "
        "сделать лишь 1250 шагов, но при 10 000 итераций (160k оценок) выходит на 182.33 ± 1.10 (17.9 м²).",
    )
    _add_bullet(
        doc,
        "Генетический алгоритм с матричным разрезом и памятью (φ = 179.59 ± 2.33; 1.39 с): ",
        "достигает 226.6 строгих хотелок при отклонении от квот 62.5 м², объединяя блоки разных родительских решений "
        "со 100% допустимостью.",
    )
    _add_bullet(
        doc,
        "Роевая 5D-настройка конструктора PSO (φ = 181.54 ± 0.17; 3.22 с на настройку): ",
        "доказывает переносимость непрерывного роя на комбинаторную задачу через пространство метапараметров: после "
        "однократного подбора θ* сам жадный конструктор работает за 5 мс с рекордно малым разбросом σ = 0.17.",
    )
    _add_bullet(
        doc,
        "Гибрид ГА + локальный поиск (post: φ = 179.75 ± 1.46; memetic: φ = 180.75 ± 1.59; ~1.1 с): ",
        "локальное уточнение убирает остаточный перекос квот до 39.7–46.7 м² и при периодическом memetic-вызове "
        "ускоряет рост целевой функции по поколениям.",
    )
    _add_bullet(
        doc,
        "Гиперэвристика UCB (φ = 185.02 ± 1.77, лучшее 187.34; 1.15 с): ",
        "занимает первое место среди всех методов курса при равном бюджете 20 000 оценок (+18.85 балла к жадному "
        "алгоритму и снижение перекоса квот в 21 раз до 23.6 м²), динамически сочетая жадный старт, направленный поиск "
        "Tabu (63.2% бюджета) и быструю шлифовку локальным спуском (22.4%).",
    )
    _add_p(
        doc,
        "Рекомендация к применению: если критична мгновенная реакция (миллисекунды) — настроенный роем конструктор; "
        "если нужна юридическая/административная прозрачность торгов между агентами — аукцион Викри; если требуется "
        "максимальная точность за минимальное время (~0.2 с) — калиброванный отжиг SA, а при наличии ~1.1 с — гиперэвристика UCB.",
    )

    _add_h2(doc, "9.3. Ограничения и что можно улучшить")
    _add_p(
        doc,
        "Анализ результатов выявляет четыре конкретных направления дальнейшего развития инструмента:",
    )
    _add_bullet(
        doc,
        "1. Точная починка квот внутри ГА: ",
        "даже при генетической памяти остаточное отклонение в ГА составляет ~62.5 м²; добавление детерминированного "
        "оператора «обмен-ремонт» квот сразу после мутации выведет ГА вровень с гиперэвристикой.",
    )
    _add_bullet(
        doc,
        "2. Аукцион «на остатке» поверх ГА/гиперэвристики: ",
        "после получения близкого к оптимальному скелета распределения, спорные 10–15% квартир можно разыграть "
        "аукционом Викри, объединив глобальную точность с прозрачностью торгов.",
    )
    _add_bullet(
        doc,
        "3. Дефицит 1-комнатных квартир (77 против 96 заявок): ",
        "как показала проверка в §1.3, 19 претендентов физически не могут получить 1-комн. квартиру; введение "
        "многокритериального Парето-фронта (пожелание vs квота vs статус) даст председателю явный набор компромиссов.",
    )
    _add_bullet(
        doc,
        "4. Динамический пересчёт при поступлении заявок: ",
        "при изменении списков претендентов в течение трёх недель (§3.2.4, работы М. Ю. Кензина) вместо полного "
        "перезапуска целесообразно запускать гиперэвристику UCB «горячим стартом» от предыдущего плана с фиксацией уже "
        "утверждённых («якорных») выдач.",
    )

    # =========================================================================
    # РАЗДЕЛ 10. ВЫВОДЫ
    # =========================================================================
    _add_h1(doc, "10. ВЫВОДЫ")
    _add_p(
        doc,
        "В рамках сквозного курса реализована единая воспроизводимая программная система решения задачи комбинаторной "
        "оптимизации с шестью классами мультиагентных и метаэвристических методов, объединённая общим оракулом, "
        "фиксированным набором данных и единой целевой функцией. Все эксперименты выполнены сериями по 10–30 прогонов "
        "с полным соблюдением жёстких ограничений (0 дублей и 0 недопустимых назначений во всех рабочих конфигурациях).",
    )
    _add_p(
        doc,
        "Что получилось: (1) построена воспроизводимая архитектура с O(1) инкрементальной оценкой Δf и 100% покрытием "
        "ключевых инвариантов автотестами; (2) на одном варианте данных количественно продемонстрирован переход от "
        "жадной линии (φ=166.17) к аукционам (снижение перекоса квот >2 раз, φ=176.8–178.1), метаэвристикам (отжиг "
        "183.08 и Tabu 182.33 при длинной траектории), ГА с матричным разрезом и генетической памятью (179.59), "
        "роевому 5D-тюнингу (181.54), memetic-гибриду ГА+ЛП (180.75) и гиперэвристике UCB (лидер, 185.02 ± 1.77 при "
        "отклонении от квот 23.6 м²); (3) подтверждены теоретические закономерности: перегретый отжиг (T0=10^6) "
        "деградирует к случайному поиску, наивный кроссовер разрушает допустимость (лишь 7% допустимых особей), а "
        "кольцевой PSO превосходит глобальный в узком овраге Rosenbrock.",
    )
    _add_p(
        doc,
        "Что не получилось (честный анализ ограничений): (1) полный перебор окрестности O(N·K) в Tabu Search ожидаемо "
        "не масштабируется на 10 000 итераций полного фонда, из-за чего при жёстком бюджете 20 000 оценок Tabu "
        "уступает одношаговому отжигу; (2) жадный спуск Best Improvement при бюджете 15 000 оценок успевает сделать "
        "лишь 1 шаг, уступая First Improvement и Stochastic; (3) упрощённый ACO на сетке K=50 упирается в шаг "
        "дискретизации и не достигает 10^-4 без адаптивного сужения ячеек; (4) при сверхкоротком бюджете (500 оценок) "
        "гиперэвристика UCB не успевает собрать статистику (175.05) и уступает одиночным методам.",
    )

    # =========================================================================
    # РАЗДЕЛ 11. ЖУРНАЛ ИСПОЛЬЗОВАНИЯ LLM
    # =========================================================================
    _add_h1(doc, "11. ЖУРНАЛ ИСПОЛЬЗОВАНИЯ LLM")
    _add_p(
        doc,
        "В соответствии с требованиями §6.4 и Приложения 3 методического пособия ниже зафиксирован журнал обращения к "
        "большим языковым моделям при проектировании программной архитектуры, отладке и оформлении текста отчёта. "
        "Все численные расчёты выполнены непосредственно скриптами Python на данной машине и проверены автотестами; "
        "числа не генерировались языковой моделью.",
    )
    llm_rows = [
        ["1", "10.12.2026", "Gemini (Antigravity)", "Разбор требований 6 ЛР из PDF-методички и проектирование структуры репозитория", "Архитектурный план и структура модулей", "Сверено с гл. 4–18 методички", "README.md, configs/var1.yaml, pyproject.toml"],
        ["2", "10.12.2026", "Gemini (Antigravity)", "Реализация детерминированного генератора, оракула и O(1) delta_move / delta_swap", "Модули data_gen.py, problem.py", "Проверено юнит-тестами (150 случ. шагов против полного пересчёта) и sha256", "src/data_gen.py, src/problem.py"],
        ["3", "10.12.2026", "Gemini (Antigravity)", "Реализация жадного алгоритма и 3 типов аукционов (1-я цена, Викри, английский)", "Модуль lab1_auction.py", "Проверено на калибровке ≥190 (получено 237), прогон 10 сидов", "src/labs/lab1_auction.py, §3"],
        ["4", "10.12.2026", "Gemini (Antigravity)", "Отладка расписания охлаждения SA (первый вариант с T0=10..1000 застревал из-за пропуска занятых квартир)", "Переписана генерация свободных/обменных соседей и 500 стадий охлаждения", "Отклонён 1-й черновик; 2-й проверен серией из 10 прогонов", "src/labs/lab2_metaheuristics.py, §4"],
        ["5", "10.12.2026", "Gemini (Antigravity)", "Реализация ГА с матричным разрезом, самоадаптацией и генетической памятью", "Модуль lab3_genetic.py", "Запуск 3A-1..3A-4, проверка 100% допустимости оракулом", "src/labs/lab3_genetic.py, §5"],
        ["6", "10.12.2026", "Gemini (Antigravity)", "Реализация PSO, Ring-PSO, ACO(K=50), GWO, GSA на numpy и 5D-свёрнутой задачи", "Модуль lab4_swarm.py", "Отклонён 1-й 3D вариант (lam_g=0 вырождался), заменён на 5D-параметризацию", "src/labs/lab4_swarm.py, §6"],
        ["7", "10.12.2026", "Gemini (Antigravity)", "Реализация Best/First/Stochastic/VNS, исправление пропуска обменов в First Impr.", "Модуль lab5_local_search.py", "Проверка test_lab5_local_search_non_worsening (0 ухудшений)", "src/labs/lab5_local_search.py, §7"],
        ["8", "10.12.2026", "Gemini (Antigravity)", "Реализация SW-UCB и канонического UCB1, исключение скрытого LS из повторного вызова greedy", "Модуль lab6_hyperheuristic.py", "Отклонён вариант со скрытым LS; проверено распределение бюджета 20k", "src/labs/lab6_hyperheuristic.py, §8"],
        ["9", "10.12.2026", "Gemini (Antigravity)", "Автоматизация графиков matplotlib и сборки отчёта DOCX по стандарту СПбГЭТУ «ЛЭТИ»", "Скрипты plotting.py, report_docx.py", "Проверена подстановка чисел из JSON, верстка таблиц и подписей", "src/plotting.py, src/report_docx.py"],
    ]
    _add_table(
        doc,
        "Таблица 11.1 — Журнал использования LLM по форме Приложения 3",
        ["#", "Дата", "Модель", "Что спросили (кратко)", "Что получили", "Проверено?", "Куда вошло"],
        llm_rows,
        col_widths_cm=[0.7, 1.8, 2.2, 3.8, 2.8, 2.8, 2.4],
        font_pt=8.5,
    )

    # =========================================================================
    # РАЗДЕЛ 12. ПРИЛОЖЕНИЕ: КОД, ВОСПРОИЗВОДИМОСТЬ И ЛИТЕРАТУРА
    # =========================================================================
    _add_h1(doc, "12. ПРИЛОЖЕНИЕ: КОД, ВОСПРОИЗВОДИМОСТЬ И ЛИТЕРАТУРА")

    _add_h2(doc, "12.1. Состав архива с кодом и команды воспроизведения")
    _add_p(
        doc,
        "Весь исходный код, конфигурации, сгенерированные данные и тесты упакованы в единый воспроизводимый архив "
        "Нерпин-Е-src.zip (и организованы как Git-проект). Воспроизведение с чистого окружения выполняется командами:",
    )
    _add_code_block(
        doc,
        "python3.13 -m venv .venv && source .venv/bin/activate\n"
        "pip install -r requirements.txt\n"
        "python -m pytest -v\n"
        "python -m run make-data --seed 42 --config configs/var1.yaml\n"
        "python -m run --lab all --seed 42 --config configs/var1.yaml\n"
        "# Быстрая проверка в усечённой конфигурации (§6.7):\n"
        "python -m run --lab all --seed 42 --truncated",
    )
    _add_p(
        doc,
        f"Контрольная сумма основного файла данных data/var1.json (SHA-256): {sha_main}.\n"
        f"Контрольная сумма усечённого файла data/var1_truncated.json (SHA-256): {sha_tr}.\n"
        f"Версия Python: {sys.version.split()[0]}; зафиксированные пакеты: requirements-frozen.txt.",
        size=12.5,
    )

    _add_h2(doc, "12.2. Список использованной литературы (по Приложению 8)")
    lit = [
        "1. Рабочая программа дисциплины «Мультиагентные технологии решения оптимизационных задач» (СПбГЭТУ «ЛЭТИ», 2026) / М. Ю. Кензин.",
        "2. Мультиагентные технологии решения оптимизационных задач: учебно-методическое пособие по лабораторным работам / М. Ю. Кензин, Е. А. Черкашин. — 2026. — 74 с.",
        "3. Ржевский С. В. Исследование операций. — СПб.: Лань, 2013. — 480 с.",
        "4. Рутковская Д., Пилиньский М., Рутковский Л. Нейронные сети, генетические алгоритмы и нечёткие системы. — М.: Горячая линия-Телеком, 2013. — 384 с.",
        "5. Пантелеев М. Г., Жандаров В. В. Интеллектуальные агенты и многоагентные системы: учеб. пособие. — СПб.: Изд-во СПбГЭТУ «ЛЭТИ», 2009.",
        "6. Станкевич Л. А. Интеллектуальные системы и технологии: учебник и практикум. — М.: Юрайт, 2021. — 397 с.",
        "7. Kenzin M., Bychkov I., Maksimkin N. A Hierarchical Approach to Intelligent Mission Planning for Heterogeneous Fleets of Autonomous Underwater Vehicles // JMSE. — 2022. — Vol. 10, No. 11. — P. 1639.",
        "8. Бычков И. В., Кензин М. Ю., Максимкин Н. В. Двухуровневый эволюционный подход к задаче многоцелевого мониторинга группой подводных аппаратов с ограничениями по энергии // Информатика и автоматика. — 2019. — Т. 18, № 2. — С. 267–301.",
    ]
    for ref in lit:
        _add_p(doc, ref, size=12.5, indent=0.0, line_spacing=1.25, space_after=3.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path


if __name__ == "__main__":
    p = build_report()
    print(f"[report] Отчёт успешно сформирован: {p.resolve()}")
