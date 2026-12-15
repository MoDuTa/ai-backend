"""실험 결과를 네트워크 없이 열 수 있는 단일 HTML로 보관한다."""

import pandas as pd


def paired_review(stations):
    """양쪽 조건에 같은 대여소·월을 맞추고 유사도도 두 점수가 있는 표본끼리 비교한다."""
    keys = ["month", "direction", "station_no", "tier"]
    wide = stations.pivot(index=keys, columns="case", values=["neighbors", "jaccard"])
    counts = wide["neighbors"]
    if len(stations) != 2 * len(wide) or counts.isna().any().any():
        raise ValueError("두 조건의 비교 모집단이 다릅니다.")
    a, b = counts[11] > 0, counts[19] > 0
    matched = wide["jaccard"].dropna()
    frame = pd.DataFrame(
        {
            "both": a & b,
            "only_11": a & ~b,
            "only_19": b & ~a,
            "j11": matched[11],
            "j19": matched[19],
        }
    ).reset_index()
    frame["year"] = frame.month.str[:4]
    season = (frame.month.str[-2:].astype(int) % 12) // 3
    frame["season"] = season.map({0: "겨울", 1: "봄", 2: "여름", 3: "가을"})
    frame = pd.concat([frame.assign(tier="all"), frame], ignore_index=True)
    results = []
    for period in ("전체", "year", "season", "month"):
        block = frame.assign(period="전체" if period == "전체" else frame[period])
        result = block.groupby(["direction", "tier", "period"], as_index=False).agg(
            stations=("station_no", "size"),
            both=("both", "sum"),
            only_11=("only_11", "sum"),
            only_19=("only_19", "sum"),
            samples=("j11", "count"),
            j11=("j11", "mean"),
            j19=("j19", "mean"),
        )
        result["scope"] = period
        results.append(result)
    return pd.concat(results, ignore_index=True)


def write_report(output, summary, grouped, aggregate):
    data = pd.concat(
        [summary.assign(tier="all"), grouped, aggregate.assign(month="all")]
    )
    records = data.to_json(orient="records", double_precision=8)
    paired = "[]"
    exclusive = "[]"
    if set(summary.case) == {11, 19}:
        inputs = [
            pd.read_parquet(output / m / "station_metrics.parquet")
            for m in summary.month.unique()
        ]
        review = paired_review(pd.concat(inputs, ignore_index=True))
        review.to_csv(output / "paired.csv", index=False, encoding="utf-8-sig")
        paired = review.to_json(orient="records", double_precision=8)
        links = pd.concat(
            [
                pd.read_parquet(output / m / "neighbors.parquet")
                for m in summary.month.unique()
            ],
            ignore_index=True,
        )
        # 한 조건에서만 이웃이 있는 기준 대여소의 모든 연결을 남긴다.
        keys = ["month", "direction", "station_no"]
        only = links[links.groupby(keys)["case"].transform("nunique") == 1]
        only.to_csv(output / "exclusive.csv", index=False, encoding="utf-8-sig")
        exclusive = (
            pd.concat([only.assign(tier="all"), only])
            .groupby(["direction", "tier", "case"], as_index=False)
            .agg(
                stations=("station_no", "nunique"),
                links=("rank", "size"),
                hours=("common_hours", "median"),
                active=("both_active_hours", "median"),
            )
            .to_json(orient="records")
        )
    (output / "report.html").write_text(
        HTML.replace("__RECORDS__", records)
        .replace("__PAIRED__", paired)
        .replace("__EXCLUSIVE__", exclusive),
        encoding="utf8",
    )


HTML = """<!doctype html>
<html lang="ko">
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>대전 타슈 · DC 이웃 비교</title>
<style>
*{box-sizing:border-box}body{background:#f5f6f9;color:#192d42;font:15px/1.55 "Malgun Gothic",sans-serif;margin:0}
main{max-width:1250px;margin:auto;padding:32px 4%}header{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px}
small,label{color:#51657c;font-size:13px}small{font-weight:bold;letter-spacing:.09em;color:#086556}
h1{letter-spacing:-.06em;font-size:clamp(25px,4vw,36px);margin:4px 0}h2{font-size:19px;margin:26px 0 10px;letter-spacing:-.03em}
select,button{font:inherit;color:inherit;background:white;padding:7px 10px;border:1px solid #cdd7df;border-radius:6px;cursor:pointer}
label{display:inline-grid;gap:4px}button{font-weight:700;padding:2px 9px;color:#106d61}
section,.grid article{background:white;border:1px solid #dee5eb;border-radius:12px;overflow:auto}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:12px;margin:15px 0}
article{padding:16px}strong{font-size:26px;display:block;margin:5px 0;font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;text-align:right;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:9px 12px;border-bottom:1px solid #e8edf2}th{background:#edf1f6;font-size:13px;color:#43566c}
td:first-child,th:first-child{text-align:left}tr:last-child td{border-bottom:0}
tr.focus{background:#dbf4ec}tbody tr:hover{background:#eff9f7}tr.focus button{background:#086556;color:white}
.bar{display:inline-block;width:82px;background:#dce5ec;height:7px;margin-right:10px;border-radius:4px;overflow:hidden}
i{display:block;background:#138776;height:100%}p,li{color:#43566c;font-size:14px}a{color:#086556}
#controls{display:flex;gap:10px;flex-wrap:wrap}summary{cursor:pointer;font-weight:700}details{margin:20px 0}
</style>
<main><header><div><small id="period"></small><h1>대전 타슈 · 수요 상관관계 이웃</h1></div>
<div id="controls">
<label>이용 방향<select id="direction"><option value="rental">대여</option><option value="return">반납</option></select></label>
<label>전월 일평균 이용량<select id="tier"><option value="all">전체 대여소</option><option value="low">10건 미만</option><option value="medium">10~50건 미만</option><option value="high">50건 이상</option></select></label>
<label>비교할 조건<select id="choice"></select></label></div></header>
<p id="basis"></p><div class="grid" id="stats" aria-live="polite"></div>
<div id="review" hidden>
<h2>11번과 19번을 같은 대여소에서 비교</h2>
<p>한 달에 이웃이 한 곳 이상 있는 대여소를 셉니다. 유사도는 두 조건 모두 전월과 비교할 수 있는 행에서 계산합니다. 계절은 적용 월 기준이며 겨울은 12~2월입니다.</p>
<section><table><thead><tr><th>기간</th><th>대상</th><th>둘 다 확보</th><th>11번만</th><th>19번만</th><th>11번 유사도</th><th>19번 유사도</th><th>공통 표본</th></tr></thead><tbody id="paired"></tbody></table></section>
<p><a href="paired.csv">월별 공통 표본 비교 CSV</a></p>
<h2>한 조건에서만 이웃을 확보한 대여소</h2>
<p>대여소 수는 같은 번호를 한 번만 셉니다. 시간은 월별 연결의 중앙값입니다.</p>
<section><table><thead><tr><th>조건</th><th>고유 대여소</th><th>월별 연결 합계</th><th>공통 시간</th><th>동시 활동</th></tr></thead><tbody id="exclusive"></tbody></table></section>
<p><a href="exclusive.csv">한 조건에서만 확보한 대여소의 연결 CSV</a></p></div>
<h2>선택한 조건의 월별 변화</h2><section><table><thead><tr><th>적용 월</th><th>이웃 확보 / 대상</th><th>확보율</th><th>연결 수</th><th>공통 시간¹</th><th>동시 활동¹</th><th>전월 유사도</th><th>비교 표본</th></tr></thead><tbody id="months"></tbody></table></section>
<h2 id="comparison">전체 기간</h2>
<p>번호를 누르면 위의 월별 결과가 바뀝니다. 확보율 막대는 현재 표의 최댓값에 맞춰 표시합니다.</p>
<section><table><thead><tr><th>번호</th><th>집계</th><th>동시 추정 0</th><th>최소 시간</th><th>이웃 확보율</th><th>10곳 확보</th><th>동시 활동¹</th><th>동시 추정률²</th><th>전월 유사도</th></tr></thead><tbody id="cases"></tbody></table></section>
<details open><summary>지표 읽는 법</summary><ul>
<li>V0는 10분 실기록이 6칸인 시간만 씁니다. V3는 이용량에 따라 빈 구간을 0건으로 추정하고 V4는 최소 활동일 조건을 추가합니다. 추정치는 이웃 탐색용입니다.</li>
<li>직전 최대 12개월의 공통 유효 시간에서 방향별 Pearson 계수가 0.5 이상인 이웃을 최대 10곳 고릅니다. 제외 조건에서는 양쪽 모두 여섯 칸이 추정인 시간만 먼저 뺍니다.</li>
<li>¹ 연결별 시간 수의 중앙값입니다. 동시 활동은 두 곳 모두 해당 방향의 거래가 양수인 시간입니다. ² 선택된 연결별로 제외 전 공통 시간 중 양쪽 모두 전부 추정인 비율을 구해서 평균냅니다.</li>
<li>확보율은 직전 달 실적이 있는 대여소 중 하나 이상 연결된 비율입니다. 같은 곳도 월마다 따로 셉니다. 이용량은 전월 도시 공백이 걸친 날을 뺀 하루 평균 대여와 반납의 합입니다.</li>
<li>전월 유사도는 전월과 이번 달의 이웃 교집합 크기를 합집합 크기로 나눈 평균입니다. 두 달 모두 대상인 대여소 중 한 달 이상 연결이 있는 곳만 셉니다. 표본이 없으면 —로 표시합니다.</li>
<li>이웃 선정 실험입니다. 예측 오차와 모델 성능은 별도 검증이 필요합니다.</li></ul></details>
<a href="aggregate.csv">전체 기간 CSV</a> · <a href="summary.csv">월별 CSV</a> · <a href="tiers.csv">이용량별 CSV</a>
</main>
<script>
const rows=__RECORDS__
const paired=__PAIRED__
const exclusive=__EXCLUSIVE__
const el=id=>document.getElementById(id)
const pct=x=>x==null?'—':(x*100).toFixed(2)+'%'
const num=x=>x==null?'—':x.toLocaleString('ko-KR')
const sim=x=>x==null?'—':x.toFixed(3)
const zero=r=>r.version==='V0'?'해당 없음':r.exclude_joint?'제외':'포함'
const dates=[...new Set(rows.filter(r=>r.month!=='all').map(r=>r.month))].sort()
const cases=[...new Set(rows.map(r=>r.case))].sort((a,b)=>a-b)
el('comparison').textContent='전체 기간 · '+cases.length+'개 조건'
el('period').textContent='대전  /  '+(cases.length===2?'6단계 DC 재검토':'5단계 DC 비교')+'     '+dates[0]+' ~ '+dates.at(-1)
el('choice').innerHTML=cases.map(i=>'<option value="'+i+'">'+i+'번</option>').join('')
el('choice').value='19'
function render(){
 const data=rows.filter(r=>r.direction===el('direction').value&&r.tier===el('tier').value)
 const all=data.filter(r=>r.month==='all')
 const c=Number(el('choice').value), row=all.find(r=>r.case===c)
 const max=Math.max(...all.map(r=>r.coverage),0.001)
 el('basis').textContent=c+'번  ·  '+row.version+'  ·  동시 추정 0건 '+zero(row)+'  ·  공통 '+row.min_hours+'시간 이상'
 const card=(label,value,hint)=>'<article>'+label+'<strong>'+value+'</strong>'+hint+'</article>'
 el('stats').innerHTML=card('이웃 확보율',pct(row.coverage),num(row.mapped)+' / '+num(row.stations)+' 대여소·월')+
 card('전월 유사도',sim(row.stability),num(row.stable_samples)+'건 비교')+
 card('공통 시간 중앙값',num(row.median_common_hours),num(row.links)+'개 연결')+
 card('동시 활동 중앙값',num(row.median_both_active_hours),'두 곳 모두 거래한 시간')
 const cells=arr=>arr.map(v=>'<td>'+v+'</td>').join('')
 el('review').hidden=!paired.length
 el('exclusive').innerHTML=cases.map(c=>{
  const item=exclusive.find(e=>e.direction===row.direction&&e.tier===row.tier&&e.case===c)
  return '<tr>'+cells([c+'번만',num(item?.stations??0),num(item?.links??0),num(item?.hours),num(item?.active)])+'</tr>'
 }).join('')
 el('paired').innerHTML=paired.filter(r=>r.direction===row.direction&&r.tier===row.tier&&r.scope!=='month').map(r=>'<tr>'+cells([r.period,num(r.stations),num(r.both),num(r.only_11),num(r.only_19),sim(r.j11),sim(r.j19),num(r.samples)])+'</tr>').join('')
 el('months').innerHTML=data.filter(r=>r.case===c&&r.month!=='all').map(r=>'<tr>'+cells([r.month,num(r.mapped)+' / '+num(r.stations),pct(r.coverage),num(r.links),num(r.median_common_hours),num(r.median_both_active_hours),sim(r.stability),num(r.stable_samples)])+'</tr>').join('')
 const bar=r=>'<span class="bar"><i style="width:'+100*r.coverage/max+'%"></i></span>'+pct(r.coverage)
 el('cases').innerHTML=all.map(r=>'<tr class="'+(c===r.case?'focus':'')+'">'+cells(['<button data-id="'+r.case+'">'+r.case+'</button>',r.version,zero(r),r.min_hours,bar(r),pct(r.full10_rate),num(r.median_both_active_hours),pct(r.mean_joint_estimated_ratio_before),sim(r.stability)])+'</tr>').join('')
}
el('controls').onchange=render
el('cases').onclick=e=>{
 const id=e.target.dataset.id
 if(!id)return
 el('choice').value=id
 render()
 el('cases').querySelector('button[data-id="'+id+'"]')?.focus({preventScroll:true})
}
render()
</script></html>"""
