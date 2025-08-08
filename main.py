import click

from src.coincidence import Generator


@click.command()
@click.option(
    "--depth", default=2, help="Number of recursive expression search applied"
)
@click.option("--skipint", default=True, help="Include integer coincidence")
@click.option("--output", default="coincidence_default.csv", help="Filename output")
@click.option("--threshold", default=1e-4, help="Tolerance value for coincidence")
@click.option("--physics", default=False, is_flag=True)
def main(depth: int, skipint: bool, output: str, threshold: float, physics: bool):
    gen = Generator(
        depth=depth,
        filepath=output,
        skip_integer=skipint,
        threshold=threshold,
        physics=physics,
    )
    gen.run()


if __name__ == "__main__":
    main()
