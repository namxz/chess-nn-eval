#include "../include/board.hpp"

#include <algorithm>
#include <limits>

#include "../include/movegen.hpp"

Board::Board() {
    clear();
    setStartingPosition();
}

void Board::clear() {
    pieces_.fill(0ULL);
    colours_.fill(0ULL);
    mailbox_.fill(Piece::NONE);

    sideToMove_ = Colour::WHITE;
    castling_ = CastlingRights::NONE;
    epSquare_ = Square::SQ_NONE;
    halfmoveClock_ = 0;
    fullmoveNumber_ = 1;
    key_ = Zobrist::castlingKey(castling_);  // The only term an empty board has
}

Key Board::enPassantKey() const {
    if (epSquare_ == Square::SQ_NONE) return 0ULL;
    Bitboard takers = pawnAttacks(flip(sideToMove_), epSquare_) &
                      pieces(sideToMove_, PieceType::PAWN);
    return takers ? Zobrist::epKey(epSquare_) : 0ULL;
}

void Board::putPiece(Piece p, Square s) {
    if (p == Piece::NONE || s == Square::SQ_NONE) return;
    if (pieceAt(s) != Piece::NONE) removePiece(s);  // Else its bits would stay behind

    size_t pIdx = static_cast<size_t>(p);
    size_t cIdx = static_cast<size_t>(colourOf(p));

    setBit(pieces_[pIdx], s);
    setBit(colours_[cIdx], s);
    key_ ^= Zobrist::pieceKey(p, s);
    mailbox_[static_cast<size_t>(s)] = p;
}

bool Board::isDeadPosition() const {
    if (pieces(PieceType::PAWN) | pieces(PieceType::ROOK) | pieces(PieceType::QUEEN)) return false;

    Bitboard knights = pieces(PieceType::KNIGHT);
    Bitboard bishops = pieces(PieceType::BISHOP);
    if (popcount(knights | bishops) <= 1) return true;

    constexpr Bitboard kDarkSquares = 0xAA55AA55AA55AA55ULL;
    return !knights && (!(bishops & kDarkSquares) || !(bishops & ~kDarkSquares));
}

// Helper function to map a character to a Piece enum
static Piece charToPiece(char c) {
    switch (c) {
        case 'P':
            return Piece::W_PAWN;
        case 'N':
            return Piece::W_KNIGHT;
        case 'B':
            return Piece::W_BISHOP;
        case 'R':
            return Piece::W_ROOK;
        case 'Q':
            return Piece::W_QUEEN;
        case 'K':
            return Piece::W_KING;

        case 'p':
            return Piece::B_PAWN;
        case 'n':
            return Piece::B_KNIGHT;
        case 'b':
            return Piece::B_BISHOP;
        case 'r':
            return Piece::B_ROOK;
        case 'q':
            return Piece::B_QUEEN;
        case 'k':
            return Piece::B_KING;

        default:
            return Piece::NONE;
    }
}

// Helper function to map a Piece enum back to a char
static char pieceToChar(Piece p) {
    switch (p) {
        case Piece::W_PAWN:
            return 'P';
        case Piece::W_KNIGHT:
            return 'N';
        case Piece::W_BISHOP:
            return 'B';
        case Piece::W_ROOK:
            return 'R';
        case Piece::W_QUEEN:
            return 'Q';
        case Piece::W_KING:
            return 'K';

        case Piece::B_PAWN:
            return 'p';
        case Piece::B_KNIGHT:
            return 'n';
        case Piece::B_BISHOP:
            return 'b';
        case Piece::B_ROOK:
            return 'r';
        case Piece::B_QUEEN:
            return 'q';
        case Piece::B_KING:
            return 'k';

        default:
            return ' ';
    }
}

void Board::setStartingPosition() { setFen(STARTING_FEN); }

bool Board::setFen(const std::string& fen) {
    Board next = *this;
    if (!next.parseFen(fen)) return false;
    // The parser sets side, castling and en passant directly, so hash once at the end
    next.key_ = Zobrist::computeHash(next);
    *this = next;
    return true;
}

// Counters stop here rather than overflow, so whatever toFen prints parses again
static constexpr int kMaxCounter = std::numeric_limits<int>::max();

// Parses a non-negative decimal counter up to kMaxCounter without throwing
static bool parseCounter(const std::string& text, int& value) {
    if (text.empty()) return false;
    value = 0;
    for (char c : text) {
        if (c < '0' || c > '9') return false;
        int digit = c - '0';
        if (value > (kMaxCounter - digit) / 10) return false;
        value = value * 10 + digit;
    }
    return true;
}

bool Board::parsePlacement(const std::string& placement) {
    int rank = 7;  // Start at rank 8 (top row)
    int file = 0;  // Start at file A

    for (char c : placement) {
        if (c == '/') {
            if (file != 8 || rank == 0) return false;
            rank--;
            file = 0;
        } else if (c >= '1' && c <= '8') {
            file += (c - '0');  // Skip empty squares
            if (file > 8) return false;
        } else {
            Piece p = charToPiece(c);
            if (p == Piece::NONE || file >= 8) return false;
            if (typeOf(p) == PieceType::PAWN && (rank == 0 || rank == 7)) return false;
            putPiece(p, makeSquare(file, rank));
            file++;
        }
    }
    if (rank != 0 || file != 8) return false;

    for (Colour c : {Colour::WHITE, Colour::BLACK}) {
        if (popcount(pieces(c, PieceType::KING)) != 1) return false;
        if (popcount(pieces(c, PieceType::PAWN)) > 8 || popcount(pieces(c)) > 16) return false;
    }
    return true;
}

bool Board::parseCastling(const std::string& castling) {
    if (castling == "-") return true;

    CastlingRights seen = CastlingRights::NONE;
    for (char c : castling) {
        bool white = (c == 'K' || c == 'Q');
        bool kingside = (c == 'K' || c == 'k');
        if (!white && c != 'k' && c != 'q') return false;

        CastlingRights right = white ? (kingside ? CastlingRights::WHITE_OO : CastlingRights::WHITE_OOO)
                                     : (kingside ? CastlingRights::BLACK_OO : CastlingRights::BLACK_OOO);
        if ((seen & right) != CastlingRights::NONE) return false;
        seen |= right;

        // A right without its king and rook at home would let castling create a rook
        int rank = white ? 0 : 7;
        Colour us = white ? Colour::WHITE : Colour::BLACK;
        if (pieceAt(makeSquare(4, rank)) == makePiece(us, PieceType::KING) &&
            pieceAt(makeSquare(kingside ? 7 : 0, rank)) == makePiece(us, PieceType::ROOK)) {
            castling_ |= right;
        }
    }
    return true;
}

// The square must be the one an enemy pawn just skipped with a double push
bool Board::parseEnPassant(const std::string& ep) {
    if (ep == "-") return true;

    bool whiteToMove = (sideToMove_ == Colour::WHITE);
    if (ep.size() != 2 || ep[0] < 'a' || ep[0] > 'h' || ep[1] != (whiteToMove ? '6' : '3')) {
        return false;
    }

    int file = ep[0] - 'a';
    Piece pushedPawn = makePiece(flip(sideToMove_), PieceType::PAWN);
    if (pieceAt(makeSquare(file, whiteToMove ? 4 : 3)) != pushedPawn ||
        pieceAt(makeSquare(file, whiteToMove ? 5 : 2)) != Piece::NONE ||
        pieceAt(makeSquare(file, whiteToMove ? 6 : 1)) != Piece::NONE) {
        return false;
    }
    epSquare_ = makeSquare(file, whiteToMove ? 5 : 2);
    return true;
}

// Returns the next whitespace-delimited field and moves 'pos' past it; empty at the end
static std::string nextField(const std::string& text, size_t& pos) {
    constexpr const char* WHITESPACE = " \t\n\v\f\r";
    size_t start = std::min(text.find_first_not_of(WHITESPACE, pos), text.size());
    pos = std::min(text.find_first_of(WHITESPACE, start), text.size());
    return text.substr(start, pos - start);
}

bool Board::parseFen(const std::string& fen) {
    clear();

    size_t pos = 0;
    const std::string placement = nextField(fen, pos);
    const std::string side = nextField(fen, pos);
    const std::string castling = nextField(fen, pos);
    const std::string ep = nextField(fen, pos);
    const std::string halfmove = nextField(fen, pos);
    const std::string fullmove = nextField(fen, pos);

    if (ep.empty()) return false;  // The first four fields are mandatory

    if (!parsePlacement(placement)) return false;

    if (side != "w" && side != "b") return false;
    sideToMove_ = (side == "w") ? Colour::WHITE : Colour::BLACK;

    if (!parseCastling(castling) || !parseEnPassant(ep)) return false;

    // Halfmove Clock & Fullmove Number keep their defaults (0 and 1) if omitted
    if (!halfmove.empty() && !parseCounter(halfmove, halfmoveClock_)) return false;
    if (!fullmove.empty() && !parseCounter(fullmove, fullmoveNumber_)) return false;
    if (!nextField(fen, pos).empty()) return false;

    // The side that just moved cannot have left its king in check
    return !isInCheck(*this, flip(sideToMove_));
}

std::string Board::toFen() const {
    std::string fen;

    // 1. Piece Placement
    for (int rank = 7; rank >= 0; rank--) {
        int emptyCount = 0;
        for (int file = 0; file < 8; file++) {
            Square s = makeSquare(file, rank);
            Piece p = pieceAt(s);

            if (p == Piece::NONE) {
                emptyCount++;
            } else {
                if (emptyCount > 0) {
                    fen += std::to_string(emptyCount);
                    emptyCount = 0;
                }
                fen += pieceToChar(p);
            }
        }
        if (emptyCount > 0) {
            fen += std::to_string(emptyCount);
        }
        if (rank > 0) {
            fen += '/';
        }
    }

    // 2. Active Color
    fen += (sideToMove_ == Colour::WHITE) ? " w " : " b ";

    // 3. Castling Rights
    std::string castlingStr;
    if ((castling_ & CastlingRights::WHITE_OO) != CastlingRights::NONE) castlingStr += 'K';
    if ((castling_ & CastlingRights::WHITE_OOO) != CastlingRights::NONE) castlingStr += 'Q';
    if ((castling_ & CastlingRights::BLACK_OO) != CastlingRights::NONE) castlingStr += 'k';
    if ((castling_ & CastlingRights::BLACK_OOO) != CastlingRights::NONE) castlingStr += 'q';
    fen += castlingStr.empty() ? "-" : castlingStr;

    // 4. En Passant Square
    fen += ' ';
    if (epSquare_ == Square::SQ_NONE) {
        fen += '-';
    } else {
        fen += static_cast<char>('a' + fileOf(epSquare_));
        fen += static_cast<char>('1' + rankOf(epSquare_));
    }

    // 5. Halfmove Clock & Fullmove Number
    fen += ' ' + std::to_string(halfmoveClock_);
    fen += ' ' + std::to_string(fullmoveNumber_);

    return fen;
}

void Board::removePiece(Square s) {
    if (s == Square::SQ_NONE) return;
    Piece p = pieceAt(s);
    if (p == Piece::NONE) return;

    size_t pIdx = static_cast<size_t>(p);
    size_t cIdx = static_cast<size_t>(colourOf(p));

    clearBit(pieces_[pIdx], s);
    clearBit(colours_[cIdx], s);
    key_ ^= Zobrist::pieceKey(p, s);
    mailbox_[static_cast<size_t>(s)] = Piece::NONE;
}

void Board::makeMove(Move m) {
    Square from = m.from();
    Square to = m.to();
    MoveFlag flag = m.flag();
    Colour us = sideToMove_;

    Piece movingPiece = pieceAt(from);
    if (movingPiece == Piece::NONE) return;

    // Take the old castling and en passant terms out of the key; the new ones go in below
    key_ ^= Zobrist::castlingKey(castling_) ^ enPassantKey();

    // Halfmove clock: reset by captures and pawn moves, otherwise advanced
    if (typeOf(movingPiece) == PieceType::PAWN || pieceAt(to) != Piece::NONE) {
        halfmoveClock_ = 0;
    } else if (halfmoveClock_ < kMaxCounter) {
        halfmoveClock_++;
    }

    // 1. Remove piece from source square
    removePiece(from);

    // 2. Handle en-passant capture
    if (flag == MoveFlag::EN_PASSANT) {
        Square capturedPawnSq = makeSquare(fileOf(to), rankOf(from));
        removePiece(capturedPawnSq);
    } else {
        // Standard capture or quiet move: remove target square
        removePiece(to);
    }

    // 3. Handle castling rook movement
    if (flag == MoveFlag::KING_CASTLE) {
        if (us == Colour::WHITE) {
            removePiece(Square::SQ_H1);
            putPiece(Piece::W_ROOK, Square::SQ_F1);
        } else {
            removePiece(Square::SQ_H8);
            putPiece(Piece::B_ROOK, Square::SQ_F8);
        }
    } else if (flag == MoveFlag::QUEEN_CASTLE) {
        if (us == Colour::WHITE) {
            removePiece(Square::SQ_A1);
            putPiece(Piece::W_ROOK, Square::SQ_D1);
        } else {
            removePiece(Square::SQ_A8);
            putPiece(Piece::B_ROOK, Square::SQ_D8);
        }
    }

    // 4. Place moving/promoted piece at destination
    if (m.isPromotion()) {
        Piece promPiece = makePiece(us, m.promotionPieceType());
        putPiece(promPiece, to);
    } else {
        putPiece(movingPiece, to);
    }

    // 5. Update En Passant square
    if (flag == MoveFlag::DOUBLE_PAWN_PUSH) {
        epSquare_ = makeSquare(fileOf(from), (rankOf(from) + rankOf(to)) / 2);
    } else {
        epSquare_ = Square::SQ_NONE;
    }

    // 6. Update Castling Rights
    if (from == Square::SQ_E1 || to == Square::SQ_E1) {
        castling_ &= ~(CastlingRights::WHITE_OO | CastlingRights::WHITE_OOO);
    }
    if (from == Square::SQ_H1 || to == Square::SQ_H1) {
        castling_ &= ~CastlingRights::WHITE_OO;
    }
    if (from == Square::SQ_A1 || to == Square::SQ_A1) {
        castling_ &= ~CastlingRights::WHITE_OOO;
    }

    if (from == Square::SQ_E8 || to == Square::SQ_E8) {
        castling_ &= ~(CastlingRights::BLACK_OO | CastlingRights::BLACK_OOO);
    }
    if (from == Square::SQ_H8 || to == Square::SQ_H8) {
        castling_ &= ~CastlingRights::BLACK_OO;
    }
    if (from == Square::SQ_A8 || to == Square::SQ_A8) {
        castling_ &= ~CastlingRights::BLACK_OOO;
    }

    // 7. Update side to move & fullmove number
    if (us == Colour::BLACK && fullmoveNumber_ < kMaxCounter) {
        fullmoveNumber_++;
    }
    sideToMove_ = flip(us);
    key_ ^= Zobrist::castlingKey(castling_) ^ enPassantKey() ^ Zobrist::sideKey();
}

// For null move pruning — flips side to move and clears en passant square
void Board::flipSideToMove() {
    key_ ^= Zobrist::sideKey() ^ enPassantKey();
    sideToMove_ = flip(sideToMove_);
    epSquare_   = Square::SQ_NONE; // En passant rights don't carry over a null move
}

