from fastmcp import FastMCP

mcp = FastMCP(name="math_tools")

@mcp.tool
def power(x: int, y: int) -> int:
    """Raise x to the power of y."""
    return x ** y

@mcp.tool
def sqrt(x: int) -> float:
    """Calculate the square root of x."""
    return x ** 0.5

@mcp.tool
def modulo(x: int, y: int) -> int:
    """Calculate x modulo y."""
    return x % y
    
if __name__ == "__main__":
    mcp.run()
