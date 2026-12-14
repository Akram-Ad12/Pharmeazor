# Corpus Sources and Collection Compliance (`docs/sources.md`)

## 1. Summary Table of Sources (4,978 Passages Total)

| Source | Authority Level | Processed Documents (Cleaned Files) | Passages (`chunks.jsonl`) | Origin URL(s) | Document / Collection Date | Collection and Extraction Method |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **ANSM Thesaurus** *(Thesaurus of Drug-Drug Interactions)* | 3 | **1** PDF document (`20230915-thesaurus-interactions-medicamenteuses-septembre-2023_pdf.txt`) | **3,367** *(3,202 interaction entries + 165 pharmacological class definitions)* | `https://ansm.sante.fr/` *(Official ANSM Reference — September 2023)* | Edition: **2023-09-15** *(September 2023)* | Official PDF reference download, page-by-page text extraction (`PyMuPDF` / `fitz`), followed by structural chunking by pharmacological class and interaction pair. |
| **Official Nomenclature (MIPH)** *(Ministry of Pharmaceutical Industry)* | 2 | **1** official spreadsheet filtered on the 40 target INNs (`nomenclature_40_drugs_clean.csv`, derived from `clean_NOMENCLATURE.VERSION.AOUT_.2026-.xlsx`) | **1,570** *(1,570 registered product records)* | `https://www.miph.gov.dz/` *(National Nomenclature of Pharmaceutical Products — August 2026 Version)* | Version: **August 2026** | Official Excel workbook download (`Nomenclature Aout 2026`, `Non Renouvelés`, `Retraits`), INN/dosage normalization, and filtering on the 40 target drugs (`clean_nomenclature_3.py`). |
| **Med'Algérie** | 4 | **3** files from search queries (`amoxicilline_html.txt`, `medal_data_raw_json.txt`, `medal_data_raw_xls.txt`) | **36** *(1 HTML window + 17 JSON windows + 18 XLS windows)* | `https://medal-dz.com/search.php?filter=DCI&dci=<DCI>&dosage=all&forme=all` *(queried for `AMOXICILLINE`, `CEFIXIME`, `CLINDAMYCINE`)* | Collected: **2026-11-20** (`2026-11-20T21:00:02Z`) | Targeted HTTP query by INN (`parser_3.py` using `requests` + `BeautifulSoup`), extraction of public catalog cards (brand name, INN, dosage form, strength, manufacturer, country), and text windowing. |
| **Pharm'Net** | 4 | **5** cleaned PDF sheets (`IBUPROFENE BEKER`, `IBUPROFENE PHYSIOPHARM`, `RAMIPRIL BEKER`, `RAMIPRIL PHYSIOPHARM`, `SPIRONOLONE`) | **5** *(5 text windows)* | `https://pharmnet-dz.com/` *(Public drug product sheets)* | Collected: **November 2026** | Manual collection of publicly accessible product PDF sheets, text extraction (`PyMuPDF`), and filtering on authorized public fields. |
| **ANPP** *(National Agency for Pharmaceutical Products)* | 1 | **0** usable documents retained in `chunks.jsonl` | **0** | `https://anpp.dz/fr/` | Attempts: **November – December 2026** | Manual collection and targeted exploration (see detailed note in Section 2). |
| **TOTAL** | — | **10** cleaned files indexed | **4,978** | — | — | — |

---

## 2. Note on ANPP: Drugs Without Usable SmPCs and Manual Collection

* **Status in Corpus:** **0 passages** from `anpp.dz` are included in `chunks.jsonl`, as no Summary of Product Characteristics (SmPC / *RCP*) or usable patient leaflet corresponding to the target specialties could be retrieved from the portal.
* **Dates and Attempts Performed (Manual Collection and Exploration):**
  * **Attempt 1 (Initial Bounded Exploration, Nov 2026):** A bounded automated check on `https://anpp.dz/fr/` (`collect_anpp_3.py`, capped at 30 pages with a 2.0 s politeness delay) showed that indexed public pages consist mainly of institutional news, regulatory press releases, and administrative forms, rather than a structured public database of downloadable SmPCs or leaflets by INN.
  * **Attempt 2 (Targeted Manual Collection, Nov – Dec 2026):** Switched to **manual collection** directly on `https://anpp.dz/fr/` (*Enregistrement*, *Nomenclature*, *Pharmacovigilance*, and document search sections) for the **40 reference INNs** (including `paracetamol`, `ibuprofen`, `amoxicillin`, `cefixime`, `clindamycin`, `ramipril`, `spironolactone`).
  * **Findings on Drugs Without Usable SmPCs:** For the Algerian specialties examined (e.g., *Doliprane*, *Paralgan*, *Expandol*, *Ibuprofène Beker/Physiopharm*, *Ramipril Beker/Physiopharm*, *Spironolactone Biogalenic*, *Amodex*, *Amoxal*), **no PDF file of an SmPC or patient leaflet is published in open access** on the ANPP portal (available sections provide at most administrative registration decisions or nomenclature lists without clinical monographs). This finding is corroborated by the collected Pharm'Net product sheets, which explicitly display `Notice (PDF) : Non disponible` (Leaflet PDF: Unavailable) and `RCP (PDF) : Non disponible` (SmPC PDF: Unavailable) for these exact specialties.

---

## 3. Clinical Content Verification: Presence of SmPCs/Leaflets vs. Nomenclature

> **Explicit Confirmation:** The current corpus (**4,978 passages**) **is not limited to a mere list of drug names** (administrative nomenclature), nor does it **contain full Algerian SmPCs or patient leaflets** (as these documents are not published in open access by ANPP, Pharm'Net, or Med'Algérie for the covered specialties).

Specifically, clinical and regulatory coverage across the corpus breaks down as follows:
1. **Clinical and Dosage-Related Data Present (3,367 passages — 67.6% of the corpus):**
   * Provided by the **ANSM Thesaurus of Drug-Drug Interactions (September 2023)**, which contains detailed clinical monographs: pharmacokinetic and pharmacodynamic mechanisms, **clinical indications/contexts**, **contraindications (`CI`)**, **not recommended combinations (`ASDEC`)**, **precautions for use (`PE`)**, **to be taken into account (`APEC`)** sections, as well as **explicit dosage thresholds** (e.g., daily acetylsalicylic acid thresholds $\ge 3\text{ g/day}$ or $\ge 500\text{ mg/dose}$, statin dose limits under co-administration, dose adjustments, and clinical management protocols).
2. **Product Identification, Dosage Forms, and Strengths Present (1,611 passages — 32.4% of the corpus):**
   * Provided by the **Official MIPH Nomenclature (1,570 passages)**, **Med'Algérie (36 passages)**, and **Pharm'Net (5 passages)**: International Nonproprietary Name (INN / *DCI*), brand name, dosage form, **unit strength** (e.g., `500MG`, `1000MG`, `120MG/5ML`), packaging, marketing authorization holder, registration number, and regulatory status (without full SmPC *Therapeutic Indications* or *Posology* sections).

---

## 4. Source Compliance and Respect for Terms of Use (Week 2 Follow-Up)

| Source | `robots.txt` (Dated Copy) | Terms of Use & Collected Scope | Compliance Measures Applied |
| :--- | :--- | :--- | :--- |
| **ANPP** (`https://anpp.dz/fr/`) | **Checked and archived on 2026-11-20** (`https://anpp.dz/robots.txt`) — allows access to public `/fr/` pages and only restricts `/wp-admin/` (except `admin-ajax.php`). | Public institutional portal of the ANPP. No explicit restriction against academic consultation of public regulatory documents. | **Manual collection only** adopted after the initial check; no large-scale automated scraping (`0` ANPP documents retained in the final corpus). |
| **Med'Algérie** (`https://medal-dz.com/`) | **Checked and archived on 2026-11-20** (`https://medal-dz.com/robots.txt`) — no `Disallow` directive on `/search.php` for public search queries. | Public database of registered medicines in Algeria (non-commercial documentary and academic use). | Strictly limited to **3 INNs** (`AMOXICILLINE`, `CEFIXIME`, `CLINDAMYCINE`) via `parser_3.py` (3 search result pages), without site-wide crawling or authentication bypass; commercial/pricing fields stripped (`clean_data_3.py`). |
| **Pharm'Net** (`https://pharmnet-dz.com/`) | **Checked and archived on 2026-11-20** (`https://pharmnet-dz.com/robots.txt`) — public access permitted for general drug sheets; professional module restricted behind authentication. | Pharm'Net terms restrict its drug-interaction checker module exclusively to licensed healthcare professionals registered with the Medical/Pharmacy Board. | **Explicit Confirmation:** **No demo interactions or data from Pharm'Net's restricted professional module were collected or used.** Only **5 public product sheets** (registration status, INN, dosage form, strength, manufacturer) were manually collected; the only interaction-related text in those 5 passages is the public banner stating that interaction details are reserved for healthcare professionals. |
| **MIPH & ANSM** (`miph.gov.dz`, `ansm.sante.fr`) | **Verified on 2026-11-20** — direct download of officially published open-access files. | Official public publications (MIPH National Nomenclature August 2026; ANSM Thesaurus September 2023) released for public health and regulatory reference. | Single download of official published files, systematic attribution of source and authority level in passage metadata (`chunks.jsonl`), with no alteration of numerical values. |
