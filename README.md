<p align="center">
  <a href="https://pasha883.online/akane">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/assets/night.png">
      <img src=".github/assets/day.png" width="100%" alt="AKANE · Сервер рекомендаций аниме, манги и ранобэ">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://pasha883.online/akane"><strong>Попробовать Akane</strong></a> &nbsp;·&nbsp;
  <a href="https://www.alphaxiv.org/abs/2612.akane-franchise-aware-sequential-recommendation"><strong>Статья</strong></a> &nbsp;·&nbsp;
  <a href="https://github.com/Pasha883/Anime-Rec-Plugin"><strong>Расширение</strong></a> &nbsp;·&nbsp;
  <a href="#локальный-запуск"><strong>Локальный запуск</strong></a>
</p>

Вы прочитали мангу и открыли AnimeLib. Что поставить на первое место — её экранизацию или аниме из незнакомой вселенной?

**Akane** собирает историю просмотров и чтения в одну последовательность. Модель отдельно оценивает знакомые и новые франшизы, а затем объединяет кандидатов в общий список. Один сервер подбирает аниме для AnimeLib, мангу и ваншоты для MangaLib, ранобэ для RanobeLib.

Здесь лежит [код сервера](akane_server/) с двумя вариантами инференса. На CPU можно обойтись **NumPy** и читать таблицу эмбеддингов с диска через `mmap`. Для запуска на CPU или GPU есть версия на **PyTorch**.

## Четыре места в подборке

Возьмём шесть вымышленных кандидатов. У каждого есть оценка модели. Нужно выбрать четыре произведения и оставить хотя бы два места для новых франшиз.

| Кандидат | Что это | Оценка | Без квоты | С квотой |
| :---: | --- | ---: | :---: | :---: |
| 1 | Экранизация прочитанной манги | 0,32 | 1 | 1 |
| 2 | Продолжение знакомой серии | 0,21 | 2 | 2 |
| 3 | Ещё одна прямая адаптация | 0,17 | 3 | — |
| 4 | Новая франшиза | 0,14 | 4 | 3 |
| 5 | Новая франшиза | 0,10 | — | 4 |
| 6 | Новая франшиза | 0,06 | — | — |

**А если отдать новым франшизам три места?**

<details>
<summary><strong>Сверить ответ</strong></summary>

Останутся **1, 4, 5, 6**. Первая экранизация сохранит своё место. Квота ограничивает состав подборки, а порядок по-прежнему зависит от оценок. [Алгоритм](akane_server/numpy_engine.py) выбирает список с максимальной суммой оценок с учётом позиции. Его результат на маленьких примерах [сравнивается с полным перебором](tests/test_akane.py).

</details>

## Локальный запуск

Для примера нужны Python 3.10+ и NumPy. Из корня репозитория выполните в отдельном виртуальном окружении

```bash
python -m pip install -r akane_server/requirements-numpy.txt
python -m akane_server.demo
python -m unittest discover -s tests -v
```

[Демо](akane_server/demo.py) покажет, как меняется четвёрка при минимуме в одно, два и три новых произведения. Оно использует тот же алгоритм, что и сервер.

> [!NOTE]
> Веса AKANE, каталог и пользовательские истории в поставку сервера не входят. Для рекомендаций без локальной модели откройте [онлайн-демо](https://pasha883.online/akane). В репозитории опубликована серверная часть, обучение исследовательских моделей в неё не входит.

### Запуск со своей моделью

Нужны совместимый набор файлов AKANE и соответствующий ему каталог. Используйте только доверенные файлы модели и кеша. Пример для каталога NumPy с `manifest.json`, `backbone.npz` и таблицами `ep_table_s*.npy`

```bash
python -m akane_server --backend numpy --bundle ./models/akane_np --catalog-cache ./data/catalog_slim.pkl
```

Откройте [интерфейс](http://127.0.0.1:8002/) или [проверьте состояние сервера](http://127.0.0.1:8002/health). Вместо готового кеша можно передать `--data-root ./data` с файлами `catalog.jsonl` и `relations.jsonl`. По умолчанию сервер доступен только на этом компьютере.

<details>
<summary><strong>PyTorch и экспорт в NumPy</strong></summary>

Нужен файл формата `akane_v2_serving`. Замените пути в командах на свои.

```bash
python -m pip install -r akane_server/requirements-torch.txt
python -m akane_server.export_numpy_bundle --src ./models/akane.pt --out ./models/akane_np
python -m akane_server --backend torch --bundle ./models/akane.pt --catalog-cache ./data/catalog_slim.pkl --device cpu
```

Для GPU укажите `--device cuda` и установите совместимую сборку PyTorch. Все параметры доступны через `python -m akane_server --help`.

</details>

### Запрос рекомендаций

`POST /api/recommend` принимает историю от старых событий к новым. В ней можно смешивать названия и числовые идентификаторы AniList. Например, запросим десять аниме, из которых хотя бы шесть относятся к незнакомым франшизам, если таких кандидатов хватает.

```json
{
  "history": ["Berserk", "Monster"],
  "media_types": ["anime"],
  "top_k": 10,
  "dedup_franchise": false,
  "dp_min_novel": 6
}
```

В `recs` возвращаются рекомендации, в `unresolved` — нераспознанные элементы истории. `dedup_franchise` убирает ближайших соседей по графу, `strict` исключает знакомые франшизы целиком. `dp_max_direct` ограничивает число прямых адаптаций. Для длинных списков оптимизация с квотой применяется к первым 32 позициям.

## Что показал эксперимент

На 12 969 запросах из когорты C мы оставили оценки модели прежними и зарезервировали восемь мест из десяти для новых франшиз. В десятку дополнительно попали **223** целевых произведения из новых франшиз, а **633** цели из знакомых франшиз выбыли. Поэтому в статье отдельно измеряются точность предсказания следующего события и состав выдачи.

Pavel Putintsev. [AKANE: Franchise-Aware Ranking and Discovery in Cross-Domain Sequential Recommendation](https://www.alphaxiv.org/abs/2612.akane-franchise-aware-sequential-recommendation). alphaXiv, 2026. [DOI 10.83249/kbsh-wv12](https://doi.org/10.83249/kbsh-wv12)

## Где что лежит

| Задача | Файлы |
| --- | --- |
| Разобрать запрос и открыть веб-интерфейс | [server.py](akane_server/server.py) |
| Найти тайтл и определить его связи с историей | [catalog_store.py](akane_server/catalog_store.py) |
| Посчитать оценки и собрать список | [NumPy](akane_server/numpy_engine.py) · [PyTorch](akane_server/engine.py) |
| Подготовить модель для NumPy | [export_numpy_bundle.py](akane_server/export_numpy_bundle.py) |

<details>
<summary><strong>От Ai и Ruby к Akane</strong></summary>

В первом поколении, Ai, использовались BERT4Rec и поиск похожих аниме по описаниям. В корне сохранены [обучение](Bert4RecTrain.py), [старый API](main.py) и [инструкция той версии](https://github.com/Pasha883/Anime-Rec-Server/blob/a9dc8451d85a26536bfc0b0e9ed308058aef3149/README.md).

Во втором поколении, Ruby, модель на базе SASRec с эмбеддингами BGE-M3 уже видела историю разных форматов. Фильтр мог убрать прямые связи с просмотренным. В третьем поколении, Akane, можно дополнительно управлять числом мест для новых франшиз. Для текущего расширения запускайте `python -m akane_server`.

</details>

[Лицензия на код Apache 2.0](LICENSE)
