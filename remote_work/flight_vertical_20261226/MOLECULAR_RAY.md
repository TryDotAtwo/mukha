# A molecular receptor on the live relay

## Prior prediction and scope

Take the minimum registered body ID before inspecting its outputs, use the existing registered eye reader and a single-aperture diagnostic. Leave every other point drive zero. Use the pulse and dark-conditioned state of [the independent receptor test](../../docs/ABSORBED_LIGHT.md). Recompute molecular chemistry from the camera signal on every step. Compare with the saved trajectory solely as a reference. Use the same light and chemistry generators across the split.

The source is continuous. Its reference to the existing release curve is V_graph = V_rest + (V_cell − V_dark). This is an assumption on the release midpoint. Both membranes evolve. In the zero-light control there are no open TRP channels in this chemistry, so the matched dark membrane needs only its gates. The active source skips the entire point update. Reject direct point drive, any return current, or a duplicate source owner. Do not silently drop arriving feedback. The scope excludes any prediction through outputs without a continuous owner.

At the first change in voltage (zero-based tick 73 in the parent), predict Δrelease = [1 − exp(−dt/τ_release)] tanh(ΔV/(2 rise))/2. At tick 73+D (91), predict Δrate per target = contacts × rate_per_contact × Δrelease × [1 − exp(−dt/τ_receptor)]. Demand the same changed target set and the previous numerical tolerance of the full-graph diagnostic. Expect hyperpolarization in directly connected L1 and L2, then depolarization in their L1 GluCl targets Mi1/Tm3 at tick 73+2D+1 (110). The extra tick follows from sampling all emitters before delivering currents. Test through the measured receptor peak plus the two-hop delay. The receptor should cross the old point voltage threshold without being queued. Compare every saved state and later output after starting a fresh owner at the first changed release with its arrival still pending.

This is a forward engineering test on a bounded interval. A successful result does not identify a natural input rate, a transfer gain, late recurrent stability, biological feedback, learning, or flight.

## Результат на полном графе

[Исходная проверка](https://github.com/TryDotAtwo/mukha/actions/runs/52122061893/job/161168978562) · [Локализация расхождения](https://github.com/TryDotAtwo/mukha/actions/runs/52122296343/job/161169731971) · [Владелец молекулярного состояния](../../simplified_flight/molecular_eye.py) · [Штатный шаг этого CPU-профиля](../../simplified_flight/live_signed_point.py) · [Разбор](../../simplified_flight/molecular_ray.py)

На графе 167 216 объектов, 25 587 572 пары и 655 443 пары под непрерывной передачей. Ветвь relay, неизвестные точечные передатчики дают нулевой ток, индукция выключена, пространственная замена APL не включалась. Белый кадр видит только диагностически выбранный рецептор №15983. Из шести исходящих пар две имеют явную непрерывную передачу Ort, к L1 №18136 (23 контакта) и L2 №20638 (25). Четыре другие не получили градуированного хозяина и не передают спайк молекулярного рецептора. Положение белого стимула по такой проверке оценить нельзя.

На протяжении 423 тактов совпали все 85 входных событий и смещённое к фону напряжение с [одиночной клеткой](../../docs/ABSORBED_LIGHT.md). Выброс изменился на такте 73. На такте 91 изменились ровно две проводимости, максимальное отличие от независимого суммирования 1,92·10⁻¹⁹ мс⁻¹ при максимальном сигнале 3,93·10⁻¹⁰ мс⁻¹. На такте 227 смещённое напряжение превысило старый спайковый порог. Во всём графе ноль точечных событий. Свежий владелец, восстановленный на границе 74 с незавершённой доставкой, дал побайтно одинаковые последующие массивы наблюдений, состояния и очередей. Генераторы и группы совпали по значениям. Это восстановление в памяти внутри одного процесса.

| Клетки | Первый сдвиг напряжения, такт с нуля | Экстремум за 42,3 мс, мВ от темноты |
|---|---:|---:|
| R1–R6, одна | 73 | +37,63850 |
| L1 | 91 | −0,31473 |
| L2 | 91 | −0,36436 |
| Mi1 | 110 | +0,23148 |
| Tm3, шесть | 110 у пяти, 111 у одной | +0,09634 |

**Заявленный критерий первого ненулевого напряжения каждой мишени не выполнен.** Проводимость изменилась на такте 110 у всех семи. Для Tm3 №106644 с одним контактом независимый десятичный расчёт первого приращения даёт +6,021·10⁻¹⁶ мВ. В окрестности −52 мВ расстояние между соседними FP64 равно 7,105·10⁻¹⁵ мВ. Прибавление к фону округляется в тот же фон. У всех семи первых отсчётов сохранённое напряжение совпадает с округлением отдельного расчёта. Временная разница между поступлением и заметным сдвигом у этой Tm3 составляет один шаг записи. Статус успешного выполнения второго задания означает сохранение диагностики. В JSON явно выставлен `strict_first_voltage=false`.

Масштаб света, перенос напряжения в выделение гистамина и замкнутая обратная связь пока не установлены по животным. Долгий ответ ограничивает [рост малых возмущений без света](EQUILIBRIUM.md). Этот результат не распространяется на остальные рецепторы, штатный GPU, поведенческий полёт или обучение.

[Данные и снимки](https://github.com/TryDotAtwo/mukha/releases/tag/molecular-ray-20261227) · [Графики](https://github.com/TryDotAtwo/mukha/releases/download/molecular-ray-20261227/visual.png)
