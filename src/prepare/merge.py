import pandas as pd

from config import ARTISTS, LISTENER_FLOOR, LISTENERS, RESOLVED


def main() -> None:
    lis = pd.read_parquet(LISTENERS)
    res = pd.read_parquet(RESOLVED)

    artists = res.merge(lis, on='id')
    artists = artists.sort_values(by=['genre', 'listeners'], ascending=[True, False])
    artists = artists[artists['listeners'] >= LISTENER_FLOOR].reset_index(drop=True)
    print(f'Kept {len(artists):,} artists with at least {LISTENER_FLOOR} monthly listeners')

    artists.to_parquet(ARTISTS)


if __name__ == '__main__':
    main()
