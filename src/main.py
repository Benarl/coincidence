from coincidence import Generator

if __name__ == "__main__":
    gen = Generator(depth=2, write=True, filepath="coincidence")
    gen.run()
    print(len(gen.expr_set))
